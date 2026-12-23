#!/usr/bin/env python3

# Go2 locomotion policy controller (ROS 2 side).
#
# Mirrors h1_fullbody_controller but serves the Go2 student policy distilled in
# /workspace/go2_demo (Isaac Lab + rsl_rl, recurrent student, 65-dim obs):
#
#   obs[0:3]   base_lin_vel                  ← /imu linear_acceleration 一次积分 (死推)
#   obs[3:6]   base_root_pos                 ← R^T * p_dr, z += spawn_height (二次积分)
#   obs[6:9]   base_ang_vel * 0.2            ← /imu angular_velocity
#   obs[9:12]  projected_gravity             ← R^T * [0,0,-1] from /imu orientation
#   obs[12:15] velocity_commands             ← /cmd_vel (x, y, yaw)
#   obs[15]    height_command                ← param (training range 0.20-0.38)
#   obs[16]    base_height                   ← 积分 z + spawn_height
#   obs[17:29] joint_pos_rel                 ← /joint_states position - default pose
#   obs[29:41] joint_vel_rel * 0.05          ← /joint_states velocity
#   obs[41:53] joint_effort * 0.01           ← /joint_states effort (real torques from bridge)
#   obs[53:65] last_action
#
# The exported TorchScript policy keeps its GRU hidden state in a registered
# buffer updated in-place across forward() calls, so plain policy(obs) at 50Hz
# preserves memory; zeroing `policy.hidden_state` resets it (on sim time reset).

import rclpy
import torch
import numpy as np
import io
import time
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState, Imu
from message_filters import Subscriber, ApproximateTimeSynchronizer


class Go2FullbodyController(Node):

    def __init__(self):
        super().__init__('go2_fullbody_controller')

        self.declare_parameter('policy_path', 'policy/go2_policy.pt')
        # Robot spawn height in the scene (training env origin z=0, root at 0.38);
        # base_root_pos z obs = dead-reckoned z + this value
        self.declare_parameter('spawn_height', 0.38)
        # target body height command fed to the policy (training range 0.20-0.38)
        self.declare_parameter('height_command', 0.25)
        self.set_parameters(
            [rclpy.parameter.Parameter(
                'use_sim_time',
                rclpy.Parameter.Type.BOOL,
                True
            )]
        )

        self._logger = self.get_logger()

        sim_qos_profile = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
            durability=rclpy.qos.DurabilityPolicy.VOLATILE,
            history=rclpy.qos.HistoryPolicy.KEEP_ALL,
        )

        self._cmd_vel_subscription = self.create_subscription(
            Twist, 'cmd_vel', self._cmd_vel_callback, qos_profile=10)

        # H1 同款消息配对: joint_states 与 imu 按时间戳配成同拍再触发 _tick,
        # 保证观测里关节角与 base 状态无错拍, 且任一流断掉就停止 tick (fail-fast)。
        # 与 H1 的差别: 用 ApproximateTime 而非精确 TimeSynchronizer ——
        # 本场景各图各有一套 ReadSimTime 节点, 若错一拍(5ms)精确匹配会永不
        # 触发(静默断流); slop=0.005 容忍一拍错位, 不牺牲同拍配对。
        self._joint_states_sub_filter = Subscriber(
            self, JointState, 'joint_states', qos_profile=sim_qos_profile)
        self._imu_sub_filter = Subscriber(
            self, Imu, 'imu', qos_profile=sim_qos_profile)
        self.sync = ApproximateTimeSynchronizer(
            [self._joint_states_sub_filter, self._imu_sub_filter],
            queue_size=10, slop=0.005)
        self.sync.registerCallback(self._tick)

        self._joint_publisher = self.create_publisher(
            JointState, 'joint_command', qos_profile=sim_qos_profile)

        self.policy_path = self.get_parameter('policy_path').value
        self.spawn_height = float(self.get_parameter('spawn_height').value)
        self.load_policy()

        self._joint_command = JointState()
        self._cmd_vel = Twist()
        # 全 IMU 死推 (H1 同款思路, 不再订阅 /odom): 线速度 = 加速度一次积分,
        # 位置/高度 = 二次积分。纯惯性推算必漂移 (速度误差线性增长、位置平方
        # 增长), 只适合短时间运行; 漂移出训练噪声分布后策略逐渐失控属预期。
        self._imu_quat = np.array([1.0, 0.0, 0.0, 0.0])  # w, x, y, z
        self._lin_vel_w = np.zeros(3)     # world-frame velocity (dead-reckoned)
        self._pos_w = np.zeros(3)         # world-frame position (dead-reckoned)
        self._dt = 0.0                    # sim-time step between ticks (IMU 积分用)

        # 12 joints in PhysX articulation order (== Isaac Lab training order,
        # verified against the bridge publisher: grouped by joint type, not by leg)
        self.joint_names = [
            'FL_hip_joint', 'FR_hip_joint', 'RL_hip_joint', 'RR_hip_joint',
            'FL_thigh_joint', 'FR_thigh_joint', 'RL_thigh_joint', 'RR_thigh_joint',
            'FL_calf_joint', 'FR_calf_joint', 'RL_calf_joint', 'RR_calf_joint',
        ]
        # default stance (UNITREE_GO2_CFG.init_state.joint_pos), in the same order
        self.default_pos = np.array(
            [0.0] * 4 + [0.8] * 4 + [-1.5] * 4)
        # per-joint action scale (ActionsCfg.JointPositionAction.scale)
        self.action_scale = np.array(
            [0.125] * 4 + [0.25] * 4 + [0.25] * 4)
        # DCMotor actuator params (explicit torque mode, 方案A)
        self._motor_kp = 25.0
        self._motor_kd = 0.5
        self._motor_effort_limit = 23.5
        self._motor_saturation_effort = 23.5
        self._motor_vel_limit = 30.0
        self._motor_vel_at_effort_lim = 30.0 * (1 + 23.5 / 23.5)   # corner velocity = 60
        self._last_position_command = self.default_pos.copy()   # q* of last publish
        self._tau = np.zeros(12)   # last commanded torque (for obs, = play 的 applied_torque)

        self._previous_action = np.zeros(12)
        self._policy_counter = 0
        self._decimation = 4              # 200Hz physics tick -> 50Hz policy
        self._last_tick_time = self.get_clock().now().nanoseconds * 1e-9
        # 节拍监护（2026-10-08 事故：图节点只在渲染拍触发，joint_states 实际
        # 60Hz → 策略 15Hz（训练 50Hz），落地必摔；用日志第一时间暴露节拍异常）
        self._rate_t0 = None
        self._rate_msgs = 0
        self._obs = np.zeros(65)
        self._action = np.zeros(12)
        self._height_command = float(self.get_parameter('height_command').value)
        # 网络输出录制（12 维 action，每策略拍 50Hz 一行，默认开启；
        # 记录的是未 clip 的原始输出，与 obs[53:65] last_action 同源）
        self._act_log = None
        try:
            self._act_log = open('/tmp/go2_act_bridge.csv', 'w')
            self._act_log.write("t," + ",".join(f"a{i}" for i in range(12)) + "\n")
            self._logger.info('action logging to /tmp/go2_act_bridge.csv')
        except Exception:
            self._act_log = None
        # 观测录制 (诊断用; log_obs 参数或环境变量开启)
        self._obs_log = None
        log_path = '/tmp/go2_obs_log.csv'
        try:
            self._obs_log = open(log_path, 'w')
            self._obs_log.write("t," + ",".join(f"o{i}" for i in range(65)) + "\n")
            self._logger.info(f'obs logging to {log_path}')
        except Exception:
            self._obs_log = None

        self._logger.info("Initializing Go2FullbodyController")
        # 显式模式守门信号: 策略已加载、即将进入 spin（exec 脚本轮询
        # ros2 topic list, 出现 /go2_controller_ready 即恢复物理）
        from std_msgs.msg import Empty
        self._ready_pub = self.create_publisher(Empty, '/go2_controller_ready', 1)
        self._ready_pub.publish(Empty())

    # ---------------- callbacks ----------------

    def _cmd_vel_callback(self, msg):
        self._cmd_vel = msg

    def _tick(self, joint_state: JointState, imu: Imu):
        """joint_states / imu 经 ApproximateTime 配对后同拍触发。"""
        now = self.get_clock().now().nanoseconds * 1e-9
        if getattr(self, '_obs_log', None) is not None:
            self._obs_log.write(f"{now:.4f}," + ",".join(f"{v:.6f}" for v in self._obs) + "\n")
        if now < self._last_tick_time:
            # sim time reset: reset LSTM memory, dead-reckoned state and action memory
            self._logger.error(
                f'{self._get_stamp_prefix()} Time jumped backwards. Resetting policy memory.')
            try:
                with torch.no_grad():
                    self.policy.hidden_state.zero_()   # GRU memory reset
            except Exception:
                pass
            self._previous_action = np.zeros(12)
            self._action = np.zeros(12)
            self._last_position_command = self.default_pos.copy()
            self._tau = np.zeros(12)
            self._policy_counter = 0
            self._rate_t0 = None
            self._rate_msgs = 0
            self._lin_vel_w = np.zeros(3)   # IMU 死推状态一并清零
            self._pos_w = np.zeros(3)
        # dt (sim time): IMU 积分步长。首拍/断流后恢复时 dt 会异常大
        # (H1 版的坑: 未收到 /clock 前 now()=0, 首拍 dt 可达数十秒, 直接
        # 灌进积分器会踢飞观测), 超过 1s 视为无效, 清零跳过本拍积分
        self._dt = now - self._last_tick_time
        if not (0.0 < self._dt < 1.0):
            self._dt = 0.0
        self._last_tick_time = now

        # 节拍监护：每 5s 仿真时间汇报一次实测频率
        self._rate_msgs += 1
        if self._rate_t0 is None:
            self._rate_t0 = now
        elif now - self._rate_t0 >= 5.0:
            js_hz = self._rate_msgs / (now - self._rate_t0)
            self._logger.info(
                f'joint_states {js_hz:.0f}Hz -> policy {js_hz / self._decimation:.0f}Hz '
                f'(expect 200Hz -> 50Hz)')
            self._rate_t0 = now
            self._rate_msgs = 0

        # 配对的 imu 即同拍状态, 缓存姿态后直接用
        q = imu.orientation
        self._imu_quat = np.array([q.w, q.x, q.y, q.z])

        obs = self._compute_observation(joint_state, self._imu_quat, imu)

        if self._policy_counter % self._decimation == 0:
            self._action = self._compute_action(obs)
            self._previous_action = self._action.copy()
            if self._act_log is not None:
                self._act_log.write(
                    f"{now:.4f}," + ",".join(f"{v:.6f}" for v in self._action) + "\n")
                self._act_log.flush()
        self._policy_counter += 1

        # 位置目标 (值只在策略拍变, 50Hz); action 不做 ±2 裁剪（不限位）
        action = self._action
        q_star = self.default_pos + action * self.action_scale
        self._last_position_command = q_star

        # 观测用的力矩: 本地 DCMotor 重构 (play 时 applied_torque 语义);
        # 隐式位置模式下驱动器在求解器内闭环, 此处只用于 obs[41:53]
        pos, vel = self._map_joint_states(joint_state)
        self._tau = self._dc_motor_torque(q_star, pos, vel)

        # 隐式位置驱动 (H1 同款): 只发位置目标, 增益/限幅在场景驱动里 (25/0.5/23.5)
        self._joint_command.header.stamp = self.get_clock().now().to_msg()
        self._joint_command.name = self.joint_names
        self._joint_command.position = q_star.tolist()
        self._joint_command.velocity = []
        self._joint_command.effort = []
        self._joint_publisher.publish(self._joint_command)

    # ---------------- actuator model ----------------

    def _map_joint_states(self, joint_state: JointState):
        """Reorder message joints -> policy order (PhysX dof 序)."""
        pos = np.zeros(12)
        vel = np.zeros(12)
        for i, name in enumerate(self.joint_names):
            if name in joint_state.name:
                idx = joint_state.name.index(name)
                pos[i] = joint_state.position[idx]
                vel[i] = joint_state.velocity[idx] if joint_state.velocity else 0.0
        return pos, vel

    def _dc_motor_torque(self, q_star, pos, vel):
        """isaaclab DCMotor 复刻: 线性扭矩-转速饱和曲线的 PD 力矩."""
        tau_pd = self._motor_kp * (q_star - pos) + self._motor_kd * (0.0 - vel)
        vc = np.clip(vel, -self._motor_vel_at_effort_lim, self._motor_vel_at_effort_lim)
        top = np.minimum(
            self._motor_saturation_effort * (1.0 - vc / self._motor_vel_limit),
            self._motor_effort_limit)
        bottom = np.maximum(
            self._motor_saturation_effort * (-1.0 - vc / self._motor_vel_limit),
            -self._motor_effort_limit)
        return np.clip(tau_pd, bottom, top)

    # ---------------- observation / action ----------------

    def _compute_observation(self, joint_state: JointState,
                             quat_wxyz: np.ndarray, imu: Imu):
        obs = self._obs

        R_bw = self.quat_to_rot_matrix(quat_wxyz).T   # world -> body

        # ---- IMU 死推 (H1 同款思路): 在世界系串链 v_w += R*a_b*dt, p_w += v_w*dt ----
        # (比 H1 直接在机体系积分 v_b += a_b*dt 多处理了旋转耦合; 机身系
        # 量一律由 R^T 变换回去, 与训练 obs 的 root frame 定义一致)
        # 前提: Isaac Sim IMU 的 linear_acceleration 不含重力分量 (H1 场景同款
        # 发布器即如此); 若换含重力(比力)的输出, 须先扣重力再积分, 否则速度每秒
        # 涨 ~9.8 m/s, 立刻失控
        lin_acc_b = np.array([
            imu.linear_acceleration.x,
            imu.linear_acceleration.y,
            imu.linear_acceleration.z
        ])
        lin_acc_w = np.matmul(R_bw.T, lin_acc_b)
        self._lin_vel_w = lin_acc_w * self._dt + self._lin_vel_w
        self._pos_w = self._lin_vel_w * self._dt + self._pos_w

        # base linear velocity in body frame (dead-reckoned)
        obs[0:3] = np.matmul(R_bw, self._lin_vel_w)

        # base_root_pos: dead-reckoned displacement rotated into body frame,
        # z += spawn_height (与 odom 版同语义: 世界系 z 偏移先加再旋转)
        delta_p = self._pos_w.copy()
        delta_p[2] += self.spawn_height
        obs[3:6] = np.matmul(R_bw, delta_p)

        # base angular velocity (IMU 传感器系, 相对根坐标系无旋转安装时两者重合) * 0.2
        av = imu.angular_velocity
        obs[6:9] = np.array([av.x, av.y, av.z]) * 0.2

        # projected gravity in body frame (姿态 quat 来自 /imu)
        obs[9:12] = np.matmul(R_bw, np.array([0.0, 0.0, -1.0]))

        # velocity commands (vx, vy, wz)
        obs[12:15] = (self._cmd_vel.linear.x, self._cmd_vel.linear.y, self._cmd_vel.angular.z)

        # height command (target) + current base height (= base_root_pos z)
        obs[15] = self._height_command
        obs[16] = delta_p[2]   # already includes spawn_height

        # joint states (reorder message -> policy order)
        pos, vel = self._map_joint_states(joint_state)

        obs[17:29] = pos - self.default_pos
        obs[29:41] = vel * 0.05
        # joint_effort obs: 上一拍命令力矩 (= play 时 applied_torque 的同源同时序)
        obs[41:53] = self._tau * 0.01
        obs[53:65] = self._previous_action

        return obs

    def _compute_action(self, obs):
        with torch.no_grad():
            t = torch.from_numpy(obs).view(1, -1).float()
            action = self.policy(t).detach().view(-1).numpy() 
            # action = np.ones(12) * 0.5
        return action

    # ---------------- utils ----------------

    @staticmethod
    def quat_to_rot_matrix(quat: np.ndarray) -> np.ndarray:
        """Quaternion (w, x, y, z) -> rotation matrix (body -> world)."""
        q = np.array(quat, dtype=np.float64, copy=True)
        nq = np.dot(q, q)
        if nq < 1e-10:
            return np.identity(3)
        q *= np.sqrt(2.0 / nq)
        q = np.outer(q, q)
        return np.array(
            (
                (1.0 - q[2, 2] - q[3, 3], q[1, 2] - q[3, 0], q[1, 3] + q[2, 0]),
                (q[1, 2] + q[3, 0], 1.0 - q[1, 1] - q[3, 3], q[2, 3] - q[1, 0]),
                (q[1, 3] - q[2, 0], q[2, 3] + q[1, 0], 1.0 - q[1, 1] - q[2, 2]),
            ),
            dtype=np.float64,
        )

    def load_policy(self):
        with open(self.policy_path, 'rb') as f:
            buffer = io.BytesIO(f.read())
        self.policy = torch.jit.load(buffer)
        self.policy.eval()
        self._logger.info(f'Loaded policy from {self.policy_path} '
                          f'(recurrent buffers: '
                          f'{hasattr(self.policy, "hidden_state")})')

    def _get_stamp_prefix(self) -> str:
        now = time.time()
        now_ros = self.get_clock().now().nanoseconds / 1e9
        return f'[{now}][{now_ros}]'


def main(args=None):
    rclpy.init(args=args)
    node = Go2FullbodyController()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
