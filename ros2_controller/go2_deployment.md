# Go2 部署笔记 —— 2026-10-09 修改定稿

> 三件套：场景 `/workspace/go2_demo/deploy/go2_ros_tutorial.usda` + runner `/workspace/go2_demo/deploy/run_go2_scene.py`（`run_bridge_scene.sh` 一键包装）+ 控制器包 `go2_fullbody_controller`。
> 对照基准：`/workspace/go2_demo/scripts/rsl_rl/play.py`（Isaac Lab 同进程回放）。

## 一、当前架构（今天实验后定稿）

**执行器模式：隐式位置驱动（H1 同款）** —— 方案 A（显式力矩）已试过并回退，原因见"关键发现"。

- 场景：12 关节驱动 kp 25 / kd 0.5 / maxForce 23.5（`apply_implicit_pd.py` 施加，对齐训练 DCMotor 标称）；图只走 `positionCommand` 通道（effortCommand 已断开）。
- 控制器：只发 `position = q*`（velocity/effort 发空）；力矩仅在本地按 DCMotor 公式重构，用于 obs[41:53]（joint_effort 观测）。
- q* 语义：`q* = default_pos + clip(action,±2) × scale`（hip 0.125 / thigh 0.25 / calf 0.25），值只在策略拍（50Hz）变，消息 200Hz 重发。

**控制器触发：ApproximateTime 配对（H1 同款 sync.registerCallback）**

- `joint_states + odom` 经 `ApproximateTimeSynchronizer(slop=0.005)` 配对触发 `_tick`，同拍观测 + fail-fast（任一流断即停 tick）。
- **不要用精确 TimeSynchronizer**：本场景两图各有一套 ReadSimTime，错一拍就永不触发（静默断流）。
- `package.xml` 已补 `message_filters` 依赖。

**场景图 QoS 全显式化**：Clock / Odometry / JointStates 三张图都接了 `ROS2QoSProfile`（reliable / volatile / keepLast / depth 10），与控制器订阅端兼容。

**启动配方（顺序随意，隐式模式下不敏感）**：

```bash
# 终端 1 — 场景 + runner（200Hz 物理直步进，定长 --seconds）
cd /workspace/go2_demo/deploy && ./run_bridge_scene.sh --seconds 600 --gui
# 终端 2 — 控制器
cd /root/IsaacSim-ros_workspaces/jazzy_ws
source /opt/ros/jazzy/setup.bash && source install/setup.bashCnG+c*Bt(6s71x4=
ros2 launch go2_fullbody_controller go2_fullbody_controller.launch.py
```

## 二、今日定稿的修改清单

| 文件 | 修改 |
|---|---|
| `deploy/go2_ros_tutorial.usda` | ① 方案 A → 回退隐式 PD（`apply_implicit_pd.py`）；② ROS_Clock、ROS_Odometry 两图新增 QoS 节点并接线 |
| `go2_fullbody_controller.py` | ① 改回只发 position（方案 A effort 版回退）；② 订阅改 ApproximateTime 配对触发 `_tick(joint_state, odom)`，删 `_odom_callback`；③ `_compute_action` 当前为定值桩（用户设 0.1）——**恢复真策略：还原 291 行推理、删 292 行硬编码，然后 colcon build** |
| `package.xml` | 补 `message_filters` 依赖 |
| `deploy/run_go2_scene.py` | ① `timeline.is_paused()` → `not timeline.is_playing()`（omni.timeline 1.0.14 无此 API）；② 进度打印 4000 步/次 + 结束时打印 `run loop finished ... NORMAL exit`（定长脚本跑完 --seconds 退出是正常行为，不是闪退） |
| `scripts/rsl_rl/play.py` | 新增 `--fixed-start-step N`：前 N 拍 fixed 动作=0（蹲姿站稳）再切 0.5，用于复刻 bridge 的准静态时序对照 |

## 三、关键发现（0.5 定值对照实验的结论）

两侧同时施加定值 0.5 动作（目标位姿 hip 0.0625 / thigh 0.925 / calf -1.375，排除策略/观测/频率变量，纯 plant 对比）：

1. **play 前扑、bridge 隐式冻结、bridge 显式抽搐** —— 三种表现指向同一结论：隐式 PD 与 DCMotor 显式力矩的 plant 差异是真实存在的。
2. **PhysX 休眠**：隐式模式下机器人安定后整段冻结（42s 内 65 维观测同一浮点数、物理照常 200Hz 步进）。**改驱动目标唤不醒睡死刚体**——真策略部署隐患，届时给 19 个刚体设 `sleepThreshold=0` 或逐拍 wakeUp。
3. **方案 A（显式力矩）抽搐根因**：四肢 17Hz 往复、力矩钉死 ±23.5（继电器极限环）。复合原因：① 0/0 驱动下首条力矩到达前腿已塌 0.71 rad，PD 暴力拽回；② "50Hz 保持力矩" × DDS 往返 → 等效死区 ~30ms，kd=0.5 弱阻尼失稳（play 同进程零延迟所以 50Hz 保持无恙——**训练语义不可直接照搬到有传输延迟的部署**）。曾做过"200Hz 重算力矩 + runner 等控制器上线"两修复，当晚应用户要求回退。
4. **控制器是拷贝式安装**：改源码必须 `colcon build --packages-select go2_fullbody_controller`，否则跑的是旧版（今天实踩：以为在跑 0.5 桩，实际 install 里是真实策略）。验证桩生效：obs[53:65] 恒 0.5、`/tmp/go2_act_bridge.csv` 存在。

## 四、已核实的一致性事实（不用再查）

| 项 | 结论 |
|---|---|
| 出生姿态 / 高度 | 两侧同：关节 0/0.8/-1.5、z=0.38（play 由 `reset_joints_by_scale(1.0,1.0)` 精确钉回） |
| 重力 / 质量 | -9.81；16.087 kg（同一 go2.usd，play 侧 base ±1kg 随机） |
| 摩擦 | 地面/机身 1.0/1.0/multiply 一致；**play 脚底随机化 [0.6,1.2]，bridge 固定 1.0=分布中点**；collisions 子树 19 路径全覆盖含 4 足 |
| 角速度单位 | 全链路 rad/s（IsaacComputeOdometry 文档 + 日志量级双证） |
| obs[3:6] base_root_pos | `R^T·(p−参考点)`，`+= spawn_height` 把参考点从出生基座高度压到地面，与训练 `env_origins`(地面) 对齐 |
| action 语义 | 12 维输出=期望位置的归一化偏移（非角度、非力矩）；H1 同构（统一 scale 0.5） |
| odom | 非传感器——图每拍读 `/World/go2/base` 物理真值换皮（零漂移零噪声） |

## 五、操作守则（踩过的坑）

1. **改控制器源码 → 必须 colcon build**（拷贝式安装）。
2. **换场景/重跑 runner 时连控制器一起重启**：首条 odom 的时机决定 obs[3:6]/obs[16] 的 z 参考点，晚启动会带常数偏置（见过 +0.3）。
3. **分析 /tmp/go2_obs_log.csv 先看 dt 分布**：控制器不重启而 runner 重跑时，时间戳归零拼接（曾把多段 200Hz 误读成 318Hz）。
4. runner 是**定长脚本**（`--seconds` 跑满即退出）；GUI launch 路径是 60Hz 边界，实验一律用 runner。
5. play 的 act 日志记录的是 policy 原始输出而非 fixed_actions；play 对照要看 4096 env 翻倒比例（域随机化），别只看 env 0。

## 六、待办 / 下一步

- [ ] **恢复真策略**（还原推理、删 0.1 桩、build）跑通行走——主目标。
- [ ] **行走时脚底打滑**（当前观察）：摩擦参数已核实一致，主嫌疑=plant 失配导致脚带水平速度触地。判别实验：A) RobotMaterial 摩擦 1.0→1.5 看滑不滑（不改=轨迹问题）；B) play 钉 foot μ=1.0 对照。
- [ ] 真策略阶段对齐 clip（bridge ±2 vs play 实际无 clip），并处理静立休眠（sleepThreshold=0）。
- [ ] 若仍异常：录部署 obs 与 play obs 逐拍 diff（`compare_obs.py` 现成）。

---

# 2026-10-10 修改 —— 全 IMU 观测 + GUI 慢动作模式

## 七、观测数据源：odom → 全 IMU 死推（控制器改造）

**第一步（混合）**：obs[6:9] 角速度 ← `/imu` angular_velocity；obs[9:12] 重力投影与 obs[3:6] 的姿态 R ← `/imu` orientation；obs[0:3] 线速度、obs[3:6] 位置、obs[16] 高度暂仍取 `/odom`。

**第二步（全死推，odom 完全退订）**：

- obs[0:3] 线速度 = `imu.linear_acceleration` 一次积分；obs[3:6] 位置与 obs[16] 高度 = 二次积分
- 积分串链在**世界系**：`v_w += R·a_b·dt`、`p_w += v_w·dt`（比 H1 的机体系直积分 `v_b += a_b·dt` 多处理了 ω×v 旋转耦合），机身系量由 R^T 变换回去；spawn_height 仍在世界系 z 上先加再旋转（语义同旧 odom 版）
- 同步器改 **joint_states + imu** 两路 ApproximateTime（slop=0.005 不变）
- 新增 `_dt`（仿真时钟差分；≤0 或 >1s 清零跳过本拍积分——规避 H1 首拍 dt 巨大灌飞积分器的坑）
- sim 时间回卷重置：`_lin_vel_w` / `_pos_w` 随 GRU 隐状态一并清零
- obs 缩放系数 0.2（角速度）/ 0.05（关节速度）/ 0.01（力矩）的出处已核实：训练配置 `go2_demo_velocity.py` 的 `ObsTerm scale`（教师/学生组同值），是输入接口契约，非可调魔数

**场景侧配套（用户完成）**：`/World/go2/base/imu/Imu_Sensor`（IsaacImuSensor，**identity 朝向** = 与根坐标系对齐）+ `ROS_Imu` 图（isaac_read_imu_node → ros2_publish_imu，话题 `/imu`）。

**两个生死判据（首跑必查）**：

1. 静止时 `ros2 topic echo /imu` 的 linear_acceleration **≈ 0**；若 ≈±9.81（输出含重力），积分前须扣重力 `a_b += R^T·(0,0,-9.81)`，否则速度每秒涨 9.8 m/s、落地即翻。
2. 死推必然漂移（速度误差线性、位置平方增长），超出训练 ±0.1 噪声分布后策略渐失控**属预期**，不是回归 bug。

**取代关系**：上文"一"中"joint_states + odom 配对"的描述已被本节取代（现为 joint_states + imu）；"五-2"odom 原点捕获时机的注意事项随 odom 退订作废。

## 八、GUI 慢动作模式（与 H1 同机制，runner 退役为备查）

**认知前提（实测确认）**：GUI 模式每渲染帧推进一个物理步。H1 在 GUI 下 `topic hz` 测得 ~60Hz 是**墙钟投影**；仿真时间轴上消息间隔 5ms（真 200Hz）、策略 50Hz，故慢动作但步态正确。与 10-08 摔车事故（仿真时间轴真 60Hz → 策略 15Hz）本质不同——判据 = **相邻消息 header.stamp 差值**（5ms=好，16.7ms=事故）。

**场景 usda 四处改动（离线 pxr 逐项复验）**：

| 改动 | 值 | 作用 |
|---|---|---|
| 层元数据 `timeCodesPerSecond` | **200**（原未设） | 每帧恰一个物理步 = H1 机制核心 |
| 12 关节 `drive targetPosition` | 转为**度**（thigh 45.8366° / calf -85.9437°） | UsdPhysics 角度约定是度；原 0.8/-1.5 是弧度误写（ROS tensor API 走弧度，不受影响） |
| 19 刚体 `physxRigidBody:sleepThreshold` | 0 | 根治休眠冻结（旧待办 #3 落地） |
| IMU 图 `execIn` 连线 | 删掉悬空的 `on_playback_tick` | 该节点图中不存在；只剩 `on_physics_step` 单触发 |
| IMU 图 `pipelineStage` | `pipelineStageSimulation` → **`pipelineStageOnDemand`**（10-10 晚补） | `on_physics_step` **仅在 on-demand 图里触发**；Simulation 态 = 图静默死、`/imu` 无输出（控制器同步器断流） |

**蹲姿瞬移（方案转折）**：原计划 USD 烘焙关节初始角不可行——该版本 PhysxJointAPI **无 jointPos 属性**（关节初始角由 joint frame 几何决定，标量写不进去）；且训练配置 `enabled_self_collisions=True`（`assets/robot/unitree.py:23`）不能关。改为修改 **isaacsim 包 `open_isaacsim_stage.py`**（`gui:=` 必经的 `--exec` 脚本）：`play()` 之后、首个物理步前用 `Articulation('/World/go2/base')` `set_joint_positions` + `set_joint_position_targets`（runner 验证过的同款代码；幂等保护 `|Δq|max<0.4` 跳过，重放/步态中不会误传送），另挂 timeline PLAY 事件兜底手动按 Play。按 `/World/go2/base` 存在性门控，H1 等其他场景零影响。**改动后必须 `colcon build --packages-select isaacsim`（jazzy_ws/install 拷贝式安装）**。

**启动（locomotion.md Go2 段已同步更新）**：

```bash
# 终端 1 — GUI 模式（蹲姿瞬移自动触发）
ros2 launch isaacsim run_isaacsim.launch.py use_internal_libs:=false play_sim_on_start:=true \
  gui:=/workspace/go2_demo/deploy/go2_ros_tutorial.usda
# 终端 2 控制器、终端 3 cmd_vel —— 与旧配方相同
```

**验证清单（按序）**：

1. 启动日志出现 `[go2] joints teleported to crouch`（没有 = isaacsim 包未 rebuild）
2. 出生直接蹲姿站立，无弹射
3. `ros2 topic echo /joint_states --field header.stamp` 相邻差 **≈5ms**（`topic hz` 显示 ~60 属墙钟投影，勿慌）
4. 控制器节拍监护报 `joint_states 200Hz -> policy 50Hz`（用仿真时钟，慢动作下照常报 200）
5. 静止时 `/imu` linear_acceleration ≈ 0（IMU 死推生死判据）
6. `/cmd_vel` 0.5 行走

**兜底阶梯**：出生仍轻微下沉 → `/World/go2` z 0.38→0.40~0.42 微调；无瞬移日志 → `colcon build --packages-select isaacsim` / 手动 Stop+Play / `play_sim_on_start:=false` 手动按 Play；极端情况回退 runner：`cd /workspace/go2_demo/deploy && ./run_go2_scene.py --seconds 600 --gui`（200Hz 构造保证）。

**取代关系**：上文"五-4"（GUI launch 是 60Hz 边界、实验一律用 runner）已被本节取代——GUI 路径现为正式模式，但**判断频率必须看 stamp 差值，勿以 `topic hz` 下结论**。

## 九、2026-10-10 待办

- [ ] 首跑过一遍八节的六项验证清单（尤其第 5 项 IMU 重力判据）
- [ ] IMU 死推漂移速率实测（`/tmp/go2_obs_log.csv` 看静止段 o0:o3 漂移量级），不可接受则考虑 EKF 融合或恢复 odom 线速度
- [ ] GUI 模式 vs runner 模式同策略行为对照（同一策略两种驱动路径的 plant 一致性）

---

# 2026-10-10 晚 —— GUI 物理频率 60Hz 事故：根因与修复（无头探针实证）

## 症状与误诊排除

现象：GUI 模式 `/odom`、`/joint_states` 的 `topic hz` 只有 ~27-30，且 **stamp 差 16.67ms（≠5ms）**——不是八节说的良性墙钟投影，而是 10-08 摔车同款「仿真时间轴真 60Hz → 策略 15Hz」。`/joint_command` 无输出 = 控制器同步器断流（`/imu` 死了）。

排除项（都查过，无罪）：进程加载的确实是改后的 usda（mtime < 进程启动）；launch 直接 open_stage_async 不新建根层；蹲姿脚本 `Articulation.initialize()` 不建 SimulationContext 也不改 tCPS（无头复测）；install 拷贝当时就同步。

## 根因（两个独立 bug）

1. **物理时间步 60Hz**：本场景 PhysicsScene 挂了 `PhysxSchemaPhysxSceneAPI`，其 schema 属性 `physxScene:timeStepsPerSecond` **默认 60**；且 PhysX 建场景时**不读 authored 值**（文件里写 200 也被忽略，回落 60），只有**运行时对属性 Set（哪怕同值）才重新应用**。H1 的 PhysicsScene 没挂这个 API，时间步直接跟 tCPS=200 走——所以 H1 没事，这是手写场景与官方场景的关键差异。无头探针链：同文件无头开图时间轴 5ms/帧（文件无罪）→ 无头+bridge 复现 16.67ms → `subscribe_physics_step_events` 测得 dt 真值 1/60、tCPS/tSPS 组合值却都是 200 → `attr.Set(200)` 后 dt 立刻 0.005。
2. **`/imu` 死图**：IMU 图 `pipelineStage = "pipelineStageSimulation"`，而 `on_physics_step` **只在 on-demand 图触发**（日志有明示 error，当时误当成噪音）。八节只删了悬空 execIn 连线，没改 pipelineStage。

## 修复（已验证）

| 文件 | 改动 |
|---|---|
| `go2_ros_tutorial.usda` | IMU 图 `pipelineStageSimulation` → `pipelineStageOnDemand` |
| `open_isaacsim_stage.py` | 新增 `_reapply_go2_timestep()`：play 后把 `tSPS.Set(tCPS)`（按 `/World/go2/base` 门控，H1 零影响）；start-on-play 路径与手动 Play 兜底 hook 都调用（Stop+Play 后也会重应用）。**改后已 `colcon build --packages-select isaacsim`** |

无头+bridge 端到端验证（domain 99 隔离）：`/joint_states`、`/odom`、`/imu` stamp 差全部 **5.00ms 整**（真 200Hz），`/imu` 复活。

## 启动日志新增判据

- 出现 `[go2] physics timestep re-applied: 200 timeStepsPerSecond`（没有 = isaacsim 包没 rebuild 或走了别的启动路径）
- 其余同八节六项清单（stamp 5ms、监护报 200Hz、`/imu` 加速度 ≈0 等）

## 补：22:16 例频率核验 + exec 脚本蹲姿竞态修复

该例实测（判据全过）：`/joint_states`、`/imu`、`/clock`、`/joint_command` stamp 差全部 5.00ms（物理 200Hz）；**策略拍 50.4Hz** 由 `/joint_command` 的 q* 值变化周期直接测得（19.8ms≈4×5ms、每拍恰 4 条消息）；墙钟 ~40Hz=渲染帧率投影，RTF≈0.2。

但该例日志暴露 exec 脚本两个问题（均已修，`colcon build --packages-select isaacsim` 已同步）：
1. **`[go2] crouch init skipped: create_articulation_view None`**——play() 后立刻单次调用蹲姿，PhysX 尚未实例化即放弃 → 该局直腿出生。修复：新增 `_go2_startup_sequence()`（暂停物理 → 泵 update + 最多 40 次重试蹲姿 → 重应用时间步 → 恢复物理；runner 验证过的暂停序），`_pose_go2_crouch` 改为返回成功与否。
2. **manual-play 钩子 `event_stream` API 不存在**（omni.timeline 1.0.14）→ 兜底从未生效。修复：优先 `get_timeline_event_stream()`，回退 `event_stream`；PLAY 事件改为调度完整启动序列。

## 探针方法论（复用）

无头复现 GUI 行为：source ROS + `LD_LIBRARY_PATH=/isaac-sim/exts/isaacsim.ros2.bridge/bin`（否则 bridge .so 起不来）+ `ROS_DOMAIN_ID=99` 隔离不污染在跑实验 + `--exec` 自带脚本 + `omni.physx.subscribe_physics_step_events` 拿物理 dt 真值（比 stamp 差更底层）。isaac-sim.sh 裸跑需 `--allow-root`。

**取代关系**：八节"每帧恰一个物理步"的机制描述仍成立，但前提是本节的时间步重应用生效。

---

# 十二、2026-10-10 深夜 —— 切换显式力矩模式（方案 A 复活，play 同款）

## 已落地的切换（全链路机械验证 ✓）

| 文件 | 改动 |
|---|---|
| `go2_ros_tutorial.usda` | 12 关节驱动 25/0.5/23.5 → **0/0/1e9**；图 ArticulationController 的 positionCommand 连线 → **effortCommand** |
| `go2_fullbody_controller_copy.py`（launch 实跑的！）与 `go2_fullbody_controller.py` | 发布改为 `effort=self._tau`（每拍 200Hz 用本条消息 (q,q̇) 重算的 DCMotor 力矩，复用原 obs 重构）；新增 `/go2_controller_ready` liveness 发布（策略加载完才创建）；新增**首拍观测健全性门**（obs[16] 离谱时清 GRU、零动作） |
| `open_isaacsim_stage.py` | `_go2_is_effort_mode()`（按驱动 stiffness==0 自检）+ 守门改等 `/go2_controller_ready`（节点发现太早——策略加载 ~10-20s 窗口无人着力会塌）+ `_disable_go2_sleep()`（19 刚体，**必须在 open 后、play 前**） |

**重要发现：launch 跑的是 `go2_fullbody_controller_copy.py`（odom 版），今早的 IMU 死推改造进了 `go2_fullbody_controller.py` 但从未被 launch——两个文件已分叉，何时切 IMU 版需改 launch 指向。**

**本轮新增的坑（都修了）**：
- 实例化后写刚体 USD 属性 → 碰撞体重建 → `simulationView invalidated` → 整机冻结雕像（obs 日志=全零直腿+零速度+23.5Nm 不动）。睡眠禁用/一切 USD 刚体写必须 **play 前**。
- 守门信号必须是"策略就绪"而非"节点出现"（后者早 ~10-20s，塌落窗口）。
- 验证编排：域隔离要每次清孤儿控制器（ros2 launch 的孤儿会持续发布污染下一轮，READY 0.5s = 污染信号）。

## 行为结论（诚实记录）：显式模式=扑腾，未站起

无头全链路（探针镜像 exec 序列 + 真控制器）多轮复现：出生蹲姿完好、力矩数值精确（首拍 3.2Nm=kp×0.1275 误差）、200Hz/50Hz 正确、无冻结；但 **t≈0.12s 脚接触瞬态把 calf |q̇| 打到 15.7 rad/s**（=5π，解算器上限，出生 0.38/0.40 均现）→ joint_vel 观测 (×0.05→0.785) 达训练噪声 8-15σ OOD → 策略 act 秒冲 ±3-4 → q* 猛摆 → 延迟 kd=0.5 阻尼压不住 → 扑腾极限环（thigh ~1.0-1.4 过折、z≈0.16-0.2、漂移 1-3m）。与 10-09 方案 A 结论一致：**play 零延迟 PD 吸收瞬态，bridge 显式带延迟失稳——训练语义不可直接照搬**。spawn 0.40 无效已还原 0.38。

## 回退路径（一行回隐式）

> **2026-10-11 凌晨已执行回退**（用户决定先回能跑的隐式基线，显式留给十三节进程内方案判决）：usda 驱动 25/0.5/23.5 + positionCommand 通道、两个控制器发布块改回 position-only、已 colcon build。无头全链路验证：position-only 命令、蹲姿保持、站立稳定（低位蹲姿 + 缓慢漂移 = 已知隐式基线行为）。exec 脚本无需回退（effort 守门按 stiffness 自检自动跳过；睡眠禁用/蹲姿重试是模式无关的修复，保留）。

```bash
cd /workspace/go2_demo/deploy && python3 - <<'EOF'
src = open('go2_ros_tutorial.usda').read()
src = src.replace('drive:angular:physics:stiffness = 0', 'drive:angular:physics:stiffness = 25')
src = src.replace('drive:angular:physics:damping = 0', 'drive:angular:physics:damping = 0.5')
src = src.replace('drive:angular:physics:maxForce = 1000000000', 'drive:angular:physics:maxForce = 23.5')
src = src.replace('prepend double[] inputs:effortCommand.connect', 'prepend double[] inputs:positionCommand.connect')
src = src.replace('SubscriberJointState.outputs:effortCommand', 'SubscriberJointState.outputs:positionCommand')
src = src.replace('custom double[] inputs:effortCommand\n', 'custom double[] inputs:positionCommand\n', 1)
open('go2_ros_tutorial.usda', 'w').write(src)
EOF
# 控制器侧: copy.py 与 main.py 的发布块改回 position=q_star.tolist()/effort=[],再 colcon build
```

## 显式模式待办（若继续）

- [ ] 瞬态掩蔽：首 ~0.3s 对 joint_vel 观测钳幅（±0.3 内=训练噪声域）或低通
- [ ] action 速率限制（q* 每拍变化限幅），压启动期力矩峰值
- [ ] 启动期 kd 增强（首 1s kd×3 渐降）——直接对症延迟阻尼不足
- [ ] 终极：进程内策略 = 零延迟 play 完全同构。**已确认两个 kit python（/workspace/isaaclab/_isaac_sim 与 /root/isaacsim）均自带 torch 2.7.0+cu128 且 CUDA 可用**（Isaac Lab 安装自带，无需装）——在 go2_lab_env.py 的 `step % DECIMATION == 0` 插入点加载 go2_policy.pt 即可，obs+推理+DCMotor 力矩全进程内，DDS 出力矩环
- [ ] 换 IMU 版控制器时改 launch 指向并核对两文件分叉

---

# 十三、终极方案设计：进程内策略（2026-10-11 设计；**当日已实施并判决完毕，见十四节**）

> 前提已就绪：两个 kit python 均自带 torch 2.7.0+cu128（CUDA 可用，十二节已确认）。
> 实施载体：`go2_lab_env.py`（代码建环境路径，十一节），主循环 `step % DECIMATION == 0` 插入点已预留。

## 目标与判决逻辑

闭环（obs→策略→DCMotor τ→施加）全部收进 Isaac Sim 进程，ROS 只剩 `/cmd_vel` 进 + 遥测出。
= play.py 的语义（零序列化、零 DDS），plant 与 play 完全同构。

判决实验（十二节"三种表现"的干净对照）：
- 进程内**站得住** + bridge 显式扑腾 → 锅 = DDS 延迟（→ 方向：obs 瞬态掩蔽/kd 补偿，或接受 bridge 只做隐式）
- 进程内**也扑腾** → 锅 = plant/策略本身（蒸馏收敛度/观测保真度），bridge 链路无罪释放

## 架构

```
Isaac Sim 进程内（go2_lab_env.py）：
  物理 200Hz（已有）
  obs 组装 65 维：直接读物理真值（tensor API），不经 ROS
  策略推理 50Hz：policy.pt TorchScript，GRU hidden_state buffer 跨调用保持
  DCMotor τ：每物理步用最新 (q,q̇) 重算（q* 50Hz 保持）→ set_joint_efforts
ROS 边界：/cmd_vel 订阅（低频）；joint_states/imu/odom 照常发布（监控用，不在环内）
```

## 实现清单（按序）

1. **数据源**（进程内真值，全部 physx tensor API——今天 invalidated 报错里正好确认过这些方法名存在）：
   - 关节 q/q̇：`getDofPositions/getDofVelocities`（或 Articulation get_joint_positions/velocities，蹲姿初始化已用过）
   - base 位姿/速度：`getRootTransforms/getRootVelocities`（世界系）→ 机身系 `R^T·v` 变换
   - obs[0:3] base_lin_vel 用**机身系真值**（= 训练 root_lin_vel_b，比 IMU 死推更贴 play）
   - obs[3:6]：`R^T·(p−p_origin)`，p_origin 出生时刻缓存；z += spawn_height
   - obs[9:12]：`R^T·[0,0,-1]`；obs[16]：世界 z（直接真值）
   - 其余维度公式照搬 `_copy.py` 的 `_compute_observation`（纯 numpy，不依赖 rclpy，可整段抄）
   - **缩放契约照抄**：角速度×0.2、joint_vel×0.05、effort×0.01（obs 接口契约，勿改）
2. **策略**：`torch.jit.load`（io.BytesIO 方式同控制器）；`policy.hidden_state.zero_()` 重置；`with torch.no_grad()`；action clip ±2；q* = default + clip×scale（hip .125/thigh .25/calf .25）
3. **力矩施加**：每物理步 `τ = DCMotor(q*, q, q̇)`（公式照抄 `_dc_motor_torque`），`art.set_joint_efforts(τ)`（**API 名明天验证**，备选 tensor `apply_dof_efforts`；再备选：进程内直接写 ArticulationController 图的输入）
4. **cmd_vel 接入**（三选一，明天查证后定）：
   a. bridge 图 `ROS2SubscribeTwist`?? 类节点 → og 变量 → python 每拍读（查 OGN 清单）
   b. 留一张迷你图：SubscriberTwist → IsaacWrite 某属性
   c. 最土：系统 python 小节点 sub cmd_vel → 写 /tmp 文件，lab env 轮询读（10Hz 足够，零依赖）
5. **多机位姿同款判据**：站立 0 cmd ≥30s sim 不倒 + `/tmp` obs 日志继续可用（进程内自己写文件）+ 与 play.py 同 policy 对照

## 预防针（已知坑，别再踩）

- **实例化后不写任何 USD 刚体/关节属性**（simulationView invalidated 雕像，十二节）；effort 走运行时 API 没事
- 策略 crash 连坐仿真进程——try/except 包推理，失败时 τ=0 并打日志
- GIL：50Hz 推理一拍几 ms，与物理步进错峰，实测应无感
- 首拍观测健全性门照搬（十二节，obs[16] 离谱清 GRU）
- GRU reset 条件：进程内自己管（无 DDS 无 sim 回卷问题；重跑实验=重启进程，天然干净）
- obs 的 joint 顺序 = PhysX dof 序（hip×4/thigh×4/calf×4），进程内读出来天然同序，无 ROS 重排问题

## 对照矩阵（跑完填）

| 配置 | 站立(0cmd 30s) | 行走(0.5m/s) | 备注 |
|---|---|---|---|
| play.py（Isaac Lab 同进程） | ✓（历史） | ✓ | 基准 |
| bridge 隐式 | ✓（历史，10-09） | 走 0.65m 摔 | |
| bridge 显式（十二节） | ✗ 扑腾 | - | 首拍瞬态+延迟失稳 |
| **进程内（本方案）** | 待测 | 待测 | 判决实验 |

---

# 十四、终极方案落地：进程内策略实施与判决（2026-10-11）

> 十三节设计的实施记录。**判决结果：进程内站立+行走双满分 → bridge 显式扑腾的锅 = DDS 延迟，策略/plant 无罪。**

## 落地形态（deploy/go2_lab_env.py，全部当日完成）

`--mode inproc`（**新默认**）/ `--mode external`（旧行为：外部控制器 + 隐式位置驱动，回归验证通过）。新增参数：`--policy`（默认=控制器包 `go2_fullbody_controller/policy/go2_policy.pt`，与 bridge 判决实验同策略同文件）、`--height-cmd`（默认 0.1=bridge 控制器同值；训练区间 [0.20,0.38] 内建议 0.3）。

| 环节 | 实现 |
|---|---|
| 驱动 | 建场景时按模式 author：inproc=**0/0/1e9**（1e9 = Isaac Lab 显式驱动写进 sim 的 effort_limit_sim 默认，力矩限幅在软件 DCMotor） |
| obs | `_InprocPolicy._compute_obs`：`get_world_poses(usd=False)`/`get_velocities`/`get_joint_positions/velocities` 全 Fabric 真值，世界系 → `R^T` 机身系；**origin=(出生x, 出生y, 0)**=训练 env_origins 精确语义（地面 z=0），obs[16]=世界 z 真值——**无需 bridge 版的 spawn_height 补偿**；缩放契约 0.2/0.05/0.01 照抄 |
| 策略 | `torch.jit.load(BytesIO)`（kit python 自带 torch 2.7.0+cu128，CPU 推理）；`hidden_state` buffer 跨拍；clip ±2；q*=default+clip×scale |
| 力矩 | 每物理步 `get_joint_*` → `_dc_motor_torque`（与控制器/actuator_pd.py 逐行同构）→ `set_joint_efforts`，q* 拍内保持——**manager_based_env.step 源码实证 apply_action 在 decimation 循环内**，此语义=play 逐拍同构 |
| cmd_vel | 十三节方案 a 落地：图 4 `ROS2SubscribeTwist`（on-demand + OnPhysicsStep）→ Python 每策略拍 `og.Controller.get` 读输出属性；**ROS 端全死也不影响运行**（读失败=零指令静站） |
| 防坑 | USD 写全部在 play 前（十二节 invalidated 教训）；推理 try/except 不连坐仿真；首拍 obs[16] 健全性门照搬；dof 序打印自检（天然=训练序） |
| 日志 | `/tmp/go2_obs_inproc.csv` + `/tmp/go2_act_inproc.csv`（与 bridge 版同格式，compare_obs.py 可直接用） |

## 测试记录（2026-10-11，无头 domain 99）

| 测试 | 结果 |
|---|---|
| 冒烟 12s，h=0.1 | 站 z=0.21 低位蹲姿静止（height_cmd 低于训练区间，策略主动蹲低=预期，与 bridge 隐式基线同表现） |
| **站立 35s，h=0.3** | **z=0.297 纹丝不动 35s**（精确跟踪 height_cmd 0.3），max\|τ\|=8Nm，无健全性门触发 |
| **行走 45s，h=0.3** | cmd_vel 0.5 从 t≈0 生效（发布窗口意外覆盖全程）：**机身系 vx 均值 +0.509 m/s**（跟踪误差 2%），z∈[0.292,0.316]，躯干倾角 ≤1.8°，**45s 从未摔倒** |
| external 回归 4s | 驱动 25/0.5/23.5、3 张图、无 inproc 机制，正常退出 |

## 对照矩阵（十三节的表，填完）

| 配置 | 站立(0cmd) | 行走(0.5m/s) | 备注 |
|---|---|---|---|
| play.py（Isaac Lab 同进程） | ✓（历史） | ✓ | 基准 |
| bridge 隐式 | ✓（10-09） | 走 0.65m 摔 | 低位蹲姿（h_cmd=0.1 低于训练区间是已知诱因） |
| bridge 显式（十二节） | ✗ 扑腾 | - | 首拍瞬态+延迟失稳 |
| **进程内（本方案）** | **✓ 35s** | **✓ 0.509m/s、45s 不摔** | **判决实验** |

## 判决与后续方向

**进程内完美 + bridge 显式扑腾 → 锅 = DDS 延迟**（十二节分析的方向确认）。含义：
- 同一策略同一 plant，去掉传输延迟后出生瞬态被零延迟 DCMotor 直接吸收（对照：bridge 显式首拍 |q̇| 冲 15.7 rad/s，进程内全程 ≤3.8）
- bridge 若要显式模式：需 obs 瞬态掩蔽 / action 速率限制 / 启动期 kd 补偿（十二节待办），或接受 bridge 只做隐式
- **进程内方案本身已可作为正式部署形态**（判据全过，GUI 模式照跑）

## 已知小事

- 无头 RTF：纯物理 2.9x → 进程内 ~0.55（200Hz 关节读写 + 50Hz 推理的开销；判据测试够用，GUI 本来就慢无影响）
- 行走测试的 cmd_vel 发布窗口本想 sim t≥8s 再开，因轮询读了上一轮的旧行数而提前到 t≈0——意外做了更严苛的"出生直接行走"测试，结果反而更强
- 出生首拍 obs 有 +0.78m/s 竖直速度（地面去穿透脉冲，maxDepen=1 所致）——play 出生同款行为，非 bug

## 启动配方

```bash
# 终端 1 — 无头判决/长跑（GUI 加 --gui）
cd /workspace/go2_demo/deploy && ./run_lab_env.sh --seconds 600 --height-cmd 0.3
# 终端 2 — 速度指令（可选；不发=静站测试）
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.5}}' --rate 10
# 提示：测试用 ROS_DOMAIN_ID=99 隔离；监控话题 /joint_states /imu /clock 照常发布
```

**取代关系**：十三节"实现清单（按序）"已全部落地（第 3 项 API 定为 `set_joint_efforts`；第 4 项定为方案 a）。

---

# 十五、触发器互换实验 + "H1 等价"探索（2026-10-11 下午，探针实证）

## 触发器互换规则（本日实证，九节教训的完整对称表）

| 触发节点 | 图的 pipelineStage 要求 | 挂靠时钟 | 物理暂停时 |
|---|---|---|---|
| `isaacsim.core.nodes.OnPhysicsStep` | **OnDemand**（Simulation 态=死图，10-10） | 物理子步（200Hz sim） | 停发 |
| `omni.graph.action.OnPlaybackTick` | **Simulation**（OnDemand 态=死图，本日实踩） | app 主循环（≈渲染帧） | 照发 |

用户曾把四图触发全换 on_playback_tick 但没换 pipelineStage → 全静默；且删节点留了 6 处悬空 connect。已修回 **on_physics_step + OnDemand**（= 10-10 验证组合），悬空连线清零（pxr 校验通过）。

## "完全 H1 等价"探索：**当日下午破案——可以做到，且已落地**

实验链（无头探针 v5：play 后 `subscribe_physics_step_events` 直测 dt 直方图；早期用外部 stamp 探针，均 domain 99）：

1. 用户 GUI 实测 H1 `/joint_states` stamp 差 **5.00ms**（连续无缺口）→ H1 文件级 200Hz 坐实。
2. go2 裸 PhysicsScene（无任何 API、无 tSPS）→ 60Hz（九节"H1 没挂新 API 故跟 tCPS 走"归因**证伪**：无 tSPS 一律回落 schema 默认 60）。
3. H1 场景无头直测（补全 `../Robots/h1_ROS.usd` 相对布局；rigged 子层缺失不影响 dt）→ **dt=5ms、3.33 步/update（60fps 时间轴下累加器跑 200Hz）**——200Hz 确在文件里。
4. 完整模仿 H1 的 PhysicsScene+层元数据（legacy API、MBP、GPU=0、minFrameRate customLayerData、start/endTimeCode）**但漏了 tSPS** → 60Hz；逐项排除 kind="scene"、机器人加载与否、GPU 开关、机器人资产内部 physicsScene（variant 层有 defaultPrim，根上的 physicsScene 是死数据永不组合）。
5. **重读 H1 usda 第 538 行：`uint physxScene:timeStepsPerSecond = 200`——之前漏读！** H1 一直 author 着 tSPS，只是挂在 **legacy `PhysxSceneAPI`** schema 名下。
6. go2 变体 = legacy `PhysxSceneAPI` + `uint physxScene:timeStepsPerSecond = 200` → **dt=5ms 文件级生效**（GPU=0/1 均可，与 GPU 无关）。

### 陷阱真身（10-10 根因重新定性）

不是"PhysX 建场景不读 authored 值"，而是：**新式 schema 名 `PhysxSchemaPhysxSceneAPI` 名下 authored 的 tSPS 在场景 init 时被忽略（回落 60）；legacy 名 `PhysxSceneAPI` 名下的同值会被正常读取**。运行时 Set 对两者都生效（10-10 补丁因此有效）。

### 生产文件最终形态（已落地+双探针验证）

```usda
def PhysicsScene "PhysicsScene" (prepend apiSchemas = ["PhysxSceneAPI"])
{ vector3f physics:gravity = (0, 0, -9.81)
  bool physxScene:enableGPUDynamics = 1        # 保持 play 同 plant
  uint physxScene:timeStepsPerSecond = 200 }   # legacy 名下 authored 生效
```
（原 bounce/CCD/stabilization/friction/solver 参数全部删除——它们本就是 PhysX 默认值，author 与否无差。）

验证：probe_v5 dt 直方图 2000×0.005；外部 stamp `/joint_states` 差 **0.005**（无头全链路，无任何运行时补丁/无 reapply）。四图保持 on_physics_step + OnDemand。**exec 的 `_reapply_go2_timestep` 保留**（attr 路径不变、Set 同值无害，兼兜 Stop+Play）；GUI 启动判据不变。

### 机制勘误（沿带更正）

- lab env（go2_lab_env.py）200Hz 的真实机制 = `SimulationContext(physics_dt)` 构造时做运行时 tSPS.Set（`physics_context.py:283` set_physics_dt 源码），其注释"不 author tSPS 从根上没坑"归因错误——现在可直接改成 legacy-API+authored 同款文件级写法。
- H1 层里的 `customLayerData.physicsSettings minFrameRate=200` 实验证明为惰性数据（加了没用）；机器各 experience 的 minFrameRate 持久值（30/15/50）与本问题无关。
- 无头 kit python 里对 tSPS 做 Set 会让时间轴卡死（GUI 里同 Set 有效）——无头探针不能复现 GUI 的 Set 后行为，但**能**可靠测 dt 与文件级机制（本日方法论）。

---

# 十一、代码建环境路径（go2_lab_env.py，2026-10-10 晚新增）

仿 `isaac-go2-ros2-isaacsim-4.5/go2/go2_env.py` 的思路在**本机可用**的形态：不用 in-process rclpy（kit py3.11 vs Jazzy cp312 不兼容，见仓库评估），ROS 边界全部走 C++ bridge 的 OmniGraph，但**场景和图都用代码建**，不手写 usda。

**文件**：`deploy/go2_lab_env.py` + `deploy/run_lab_env.sh`（环境配方同 run_bridge_scene.sh：bridge bin/jazzy/lib 进 LD_LIBRARY_PATH、RMW fastrtps、unset ISAACSIM_ROOT_PATH、`/workspace/isaaclab/_isaac_sim/python.sh`）。

**与 usda 路径的等价/差异**：

| 项 | 实现 |
|---|---|
| 物理 200Hz / 策略拍 50Hz | `SimulationContext(physics_dt=1/200)` 运行时显式下发（decimation=4 语义；不 author tSPS → 十节那个 init 坑从根上不存在） |
| 场景 | 代码建：地面 Plane+材质 1.0/1.0/multiply、DomeLight、引用训练 go2.usd（z=0.38）、12 关节增益 25/0.5/23.5、19 碰撞体绑 RobotMaterial、19 刚体 sleepThreshold=0+maxDepen=1、IMU 传感器 prim（identity 朝向） |
| 图 | og.Controller 代码建 3 张（节点类型/接线与 usda 逐字一致），**建图配置里传 `pipeline_stage: GRAPH_PIPELINE_STAGE_ONDEMAND`**（九节教训） |
| 蹲姿 | play→暂停→Articulation 摆关节+钉目标→恢复（runner 验证顺序，进程内完成，无需 exec 脚本） |
| 主循环 | `physics._step()` 直步物理（runner 同款，200Hz 保证）；策略拍边界 `step % 4 == 0` 处留了进程内策略插入点（需先给 kit python 装 torch，磁盘紧张暂缓） |

**验证（2026-10-10 无头 domain 99）**：`/joint_states`、`/imu`、`/clock` stamp 差全部 5.00ms（min=max 零抖动）；`/joint_command` Subscription count 1；12 dof 蹲姿初始化；出生高度自检 **base world z=0.380**；无头纯物理 ~2.9x RT。

**og.Controller 建 on-demand 图的正确姿势（三种做法两负一正）**：
1. ✗ 建完图再改 prim 的 `pipelineStage` 属性——功能生效（stamp 5ms）但建图瞬间 `OnPhysicsStep` 已按默认 SIMULATION 检查过，每图打一条 error；且 /imu 偶发 10ms 间隙（半重配置状态）。
2. ✗ 预先 `DefinePrim(path, 'OmniGraph')` 带 on-demand 属性再 edit——`CreateGraphAsNode` 包不住已存在的 prim，直接 `OmniGraphError` 崩掉。
3. ✓ **edit 的图配置 dict 里传 `'pipeline_stage': og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_ONDEMAND`**——`graph_controller.py __create_graph` 用 dict 键覆盖默认（默认是 `GRAPH_PIPELINE_STAGE_SIMULATION`），建图即 on-demand，零告警零抖动。注意枚举名是 `ONDEMAND`（无下划线）。

**已知注意**：无头 RTF>1 时墙钟到达 ~600Hz，深度 10 的订阅端会丢消息（实测 /imu 偶见 10ms 间隙）——**GUI 模式（墙钟≈渲染帧率）无此问题**；若要做无头高速跑，控制器订阅深度需加大。

**启动**：

```bash
cd /workspace/go2_demo/deploy && ./run_lab_env.sh --seconds 600 --gui   # 终端 1
# 终端 2 控制器、终端 3 cmd_vel —— 与 usda 路径完全相同（话题契约一致）
```

**进程内 API 的坑（本轮实踩）**：该安装 `SimulationApp` 接受 dict 不接受 kwargs；`UsdPhysics.PhysicsMaterial`/`MaterialAPI.Create*Attr`/`Scene.CreateGravityVectorAttr` 均不存在——材质按 usda 属性名直接 author（`UsdShade.Material` + `physics:dynamicFriction` 等 + `material:binding:physics` rel）、重力直接 author `physics:gravity` vector3f；**引用 payload 的 Xform 上 `XformCommonAPI.SetTranslate` 会静默失败**（reference 把 payload 根的 xformOpOrder 组合上来 → "incompatible xformable" 警告 → 机器人留在 z=0 半埋地里，GUI 首跑实踩）——必须像 usda 那样直接 author `xformOp:translate/orient/scale + xformOpOrder`（quat 要 `Gf.Quatd`，裸 tuple 会类型不匹配）；`impl.articulation.Articulation` 无 `get_world_pose`、`XformCache` 无 `ComputeLocalToWorldTransform`——出生高度自检退回读 authored translate（本地层意见组合必胜，实测 0.380）。

**GUI 首跑日志的已知噪音（勿慌）**：bridge 启动时 rclpy import 告警（C++ 桥不依赖，红鲱鱼）；`ArticulationController ... create_articulation_view` 首拍告警（v4 笔记已记的瞬态，图节点每拍重试自愈）；`omni.timeline` deprecated 告警（SimulationContext 内部）。`XMLPARSER realpath failed` = FASTRTPS_DEFAULT_PROFILES_FILE 指向不存在的相对路径——wrapper 已钉绝对路径（与控制器配方对称，强制 UDP 关 SHM）。

## 补：lab_env external 模式 /joint_command 静默 bug（2026-10-11 傍晚）

**症状**：`run_lab_env.sh --mode external` 下无人发 /joint_command。**根因**：lab_env 只建了 Clock/JointStates/Imu 三张图、漏了 /odom（十一节"话题契约与 usda 一致"的说法勘误——当时只验了 stamp 与订阅计数）；launch 跑的 `_copy.py` 控制器是 odom 版（joint_states+odom 配对触发），无 /odom 则同步器永不触发、静默不发。**修复**：go2_lab_env.py 补图 4 ROS_Odometry（仅 external 模式，接线与 usda 逐字一致；inproc 的 CmdVel 图顺延为图 5）。端到端验证（domain 99，真控制器）：/odom 与 /joint_command 各 Publisher 1/Subscription 1，控制器上线 ~4s 即发布。

## 补：hybrid 模式（外部指令 + 进程内显式力矩，2026-10-11 夜）

`go2_lab_env.py --mode hybrid`：外部控制器照常发 `/joint_command` q*（setpoint 语义，容忍 DDS 延迟），本进程每物理步读图缓存目标 → 当拍 (q,q̇) 重算 DCMotor τ → `set_joint_efforts`（力矩环零延迟 = play 同构）。驱动 0/0/1e9；图 4 张（Clock/JointStates/**Odometry**/Imu，odom 图为 hybrid/external 共用）。用途：隔离"隐式驱动模型"与"DDS obs 延迟"两个变量——若 hybrid ≈ inproc 而 ≠ external 隐式，则剩余差距全在驱动模型。

**本轮踩的三个坑（都已修）**：
1. **节点名**：lab_env 图 2 的订阅节点叫 `SubscribeJointState`（无 r！usda 里才叫 SubscriberJointState）——字符串路径与 handle 匹配全因拼错而永久失败，症状 ext_cmd=0。
2. **og.Controller.get 字符串路径对本图节点 lookup 永久失败**（"Failed trying to look up attribute"，与消息到达无关）；改 handle 式：`og.get_graph_by_path(...).get_nodes()` 按 `get_prim_path()` 尾段找节点 → `node.get_attribute(...)` → 逐拍 `attr.get()`。
3. **长暂停守门会锁死 articulation**（关节钉死蹲姿、tau 恒定、obs/odom 各说各话——十二节雕像变体）：ros2 CLI 在 kit 进程内必崩（rc=1 traceback）导致 180s 轮询空转，而 180s 暂停+泵 update 本身就把 view 弄失效。改**固定 25s 墙钟宽限**（无 CLI 无长暂停）；用法=先起控制器再起 lab env。
4. 附带：odom 语义再确认——`IsaacComputeOdometry.position` 是**相对图启动位姿**的里程（非世界系）；控制器再捕获自己的原点=双重偏移，usda 路径两者都在出生位所以抵消。hybrid 首条 odom 时机决定 obs z 偏置（宽限窗内上线≈零偏置，晚上线≈+12cm 钉死，五-2 坑）。

**验证（domain 99，先控制器后 lab env，40s 静站）**：z_true=0.301 / obs z=0.293 稳定（≈h_cmd 0.3），关节真实运动、力矩 8.8Nm、ext_cmd=1、`[hybrid] external q* received` 出现——闭环成立，静站与 inproc（0.297）对齐。行走（cmd_vel）未测，待跑。

# 十六、方案A 复活对照组：τ 走 DDS = 扑腾（同日 A/B 闭环，2026-10-11 夜）

用户要求复活真·方案A（控制器算 τ → /joint_command.effort 字段 → 图 effortCommand 通道）做对照组。exec 脚本曾短暂加入进程内力矩驱动（hybrid 移植版），应用户要求已复原；对照组按原教旨方案A 跑：usda 驱动 0/0/1e9 + AC 连线 effortCommand + _copy.py 发 effort=τ（每条消息现算 200Hz）。

**结果（GUI 模式、静站期即见分晓，4297 拍 obs）**：
- max|qd| 长期钉 **28-30 rad/s**（= DCMotor vel_limit，四肢高速甩动）
- max|tau| 全程钉死 **23.5Nm**（饱和继电器极限环）
- z 在 0.385-0.442 高频弹跳（非站立）
- 与十二节记录完全一致，扑腾签名无歧义。

**同日同场 A/B 对照（DDS 延迟定罪的最后拼图）**：同 usda、同控制器、同策略——
τ 绕 DDS（方案A）= 扑腾；τ 进程内（lab env hybrid，用户实测行走成功）= 站立+行走。
setpoint/feedback 延迟容忍原则的实证闭环。

**当晚踩的配套坑（复用价值）**：
1. **GUI launch 路径的 bridge .so 需要 LD_LIBRARY_PATH 带 $BRIDGE/bin 与 $BRIDGE/jazzy/lib**——我的测试 shell 没带导致前 4 轮全空转（症状：/joint_states /clock Publisher count=0，日志有 "Could not load libisaacsim.ros2.bridge.jazzy.so" + 一串 "Could not find node type interface"）。用户平时 shell 环境自带所以没见过。
2. root 跑 launch 需 `custom_args:=--allow-root`；headless:=native 在本机不走物理步（原因未查，改真 GUI 跑通）。
3. 自杀式 kill 陷阱 ×3：pgrep -f 的模式串匹配到自己 shell 的命令行（命令里含 usda 路径明文）。教训：kill 脚本与含目标路径明文的命令必须分开跑。

**收尾状态（已全部复原到隐式基线）**：usda 25/0.5/23.5 + positionCommand（pxr 校验过）；_copy.py position-only（已 build）；exec 脚本无力矩驱动（= 十二节守门版）。方案A 三处改动如需复活：驱动 0/0/1e9 + AC 连线换 effortCommand + 发布块发 effort=τ。
