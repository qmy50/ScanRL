from __future__ import annotations

from dataclasses import MISSING
import math

import torch

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING


class UniformHeightCommand(CommandTerm):
    """均匀采样的基座高度指令，shape (num_envs, 1)。

    平地版本：地形是 plane（原点 z=0），世界系 root z 即离地高度，直接用世界系。
    阶段1（纯速度）：ranges 保持默认 (0.30, 0.30) 常数（Go2 默认站高约 0.30）；
    阶段2（高度跟踪）：放宽到 (0.20, 0.38)，见 GO2RobotDemoHeightWideEnv。
    """

    cfg: UniformHeightCommandCfg

    def __init__(self, cfg: UniformHeightCommandCfg, env):
        super().__init__(cfg, env)
        self._cmd = torch.zeros(self.num_envs, 1, device=self.device)
        # metric 必须是 (num_envs,) 张量：基类 reset 会按 env_ids 索引取均值并清零，存标量会 IndexError
        self.metrics["error_abs"] = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        r = self.cfg.ranges
        self._cmd[env_ids, 0] = r.min_h + (r.max_h - r.min_h) * torch.rand(
            len(env_ids), device=self.device
        )

    def _update_command(self):
        pass  # 指令保持常值，直到下次重采样

    def _update_metrics(self):
        # 与 UniformVelocityCommand 一致：按重采样周期归一化的时间平均误差
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt
        z = self._env.scene[self.cfg.asset_name].data.root_pos_w[:, 2]
        self.metrics["error_abs"] += torch.abs(z - self._cmd[:, 0]) / max_command_step

    @property
    def command(self):
        return self._cmd


@configclass
class UniformHeightCommandCfg(CommandTermCfg):
    @configclass
    class Ranges:
        min_h: float = 0.38  # 阶段1：默认站高，范围退化成常数
        max_h: float = 0.38

    class_type: type[CommandTerm] = UniformHeightCommand
    ranges: Ranges = Ranges()
    asset_name: str = "robot"


class DiscreteHeightCommand(UniformHeightCommand):
    """从固定高度集合中离散采样基座高度指令，shape (num_envs, 1)。

    用于只关心有限档位（例如 0.25 m 趴下走、0.35 m 正常走）的任务；
    观测维度、奖励项和对称增强规则与 UniformHeightCommand 完全一致。
    """

    cfg: DiscreteHeightCommandCfg

    def __init__(self, cfg: DiscreteHeightCommandCfg, env):
        super().__init__(cfg, env)
        if len(cfg.heights) != len(cfg.probs):
            raise ValueError("DiscreteHeightCommandCfg: heights 与 probs 长度必须一致")
        self._heights = torch.tensor(cfg.heights, dtype=torch.float32, device=self.device)
        probs = torch.tensor(cfg.probs, dtype=torch.float32, device=self.device)
        self._probs = probs / probs.sum()

    def _resample_command(self, env_ids):
        idx = torch.multinomial(self._probs, len(env_ids), replacement=True)
        self._cmd[env_ids, 0] = self._heights[idx]


@configclass
class DiscreteHeightCommandCfg(UniformHeightCommandCfg):
    """离散高度指令配置：默认两档 0.25 m / 0.35 m，各 50% 概率。"""

    heights: tuple[float, ...] = (0.25, 0.35)
    probs: tuple[float, ...] = (0.5, 0.5)
    class_type: type[CommandTerm] = DiscreteHeightCommand


class TurnInPlaceVelocityCommand(UniformVelocityCommand):
    """在原有速度指令基础上加入“原地转向”模式。

    rel_turn_in_place_envs 比例的环境会被采样为原地转向：vx=vy=0，保留随机 wz。
    不能复用 rel_standing_envs，因为 standing 会把角速度也清零。
    """

    cfg: TurnInPlaceVelocityCommandCfg

    def __init__(self, cfg: TurnInPlaceVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.is_turning_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        r = torch.rand(len(env_ids), device=self.device)
        self.is_turning_env[env_ids] = r <= self.cfg.rel_turn_in_place_envs
        # reset 只调用 _resample_command，不调用 _update_command；
        # 这里立即清零，保证 reset 后第一帧观测里就是正确的原地转指令。
        turn_ids = self.is_turning_env.nonzero(as_tuple=False).flatten()
        if len(turn_ids) > 0:
            self.vel_command_b[turn_ids, :2] = 0.0

    def _update_command(self):
        super()._update_command()
        turn_ids = self.is_turning_env.nonzero(as_tuple=False).flatten()
        if len(turn_ids) > 0:
            self.vel_command_b[turn_ids, :2] = 0.0

    def __str__(self) -> str:
        return super().__str__() + f"\n\tTurning probability: {self.cfg.rel_turn_in_place_envs}"


@configclass
class TurnInPlaceVelocityCommandCfg(UniformLevelVelocityCommandCfg):
    """带原地转向模式的速度指令配置。"""

    rel_turn_in_place_envs: float = 0.30
    class_type: type[CommandTerm] = TurnInPlaceVelocityCommand


class WorldForwardVelocityCommand(CommandTerm):
    """世界系前向速度指令，shape (num_envs, 3)：[world_vx, world_vy, yaw_rate]。

    与 UniformVelocityCommand 的机体系指令不同，这里的 vx 固定沿世界 +x；
    策略需要结合 base_pose 和 yaw_abs / lin_pos_y 奖励保持朝向。
    """

    cfg: WorldForwardVelocityCommandCfg

    def __init__(self, cfg: WorldForwardVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self._cmd = torch.zeros(self.num_envs, 3, device=self.device)
        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        self._cmd[env_ids, 0] = (
            self.cfg.vx_range[0]
            + (self.cfg.vx_range[1] - self.cfg.vx_range[0])
            * torch.rand(len(env_ids), device=self.device)
        )
        self._cmd[env_ids, 1] = (
            self.cfg.vy_range[0]
            + (self.cfg.vy_range[1] - self.cfg.vy_range[0])
            * torch.rand(len(env_ids), device=self.device)
        )
        self._cmd[env_ids, 2] = 0.0

    def _update_command(self):
        pass

    def _update_metrics(self):
        max_command_step = self.cfg.resampling_time_range[1] / self._env.step_dt
        vel_w = self.robot.data.root_lin_vel_w
        yaw_rate = self.robot.data.root_ang_vel_b[:, 2]
        self.metrics["error_vel_xy"] += (
            torch.linalg.norm(self._cmd[:, :2] - vel_w[:, :2], dim=1) / max_command_step
        )
        self.metrics["error_vel_yaw"] += torch.abs(self._cmd[:, 2] - yaw_rate) / max_command_step

    @property
    def command(self):
        return self._cmd


@configclass
class WorldForwardVelocityCommandCfg(CommandTermCfg):
    asset_name: str = "robot"
    vx_range: tuple[float, float] = (0.3, 0.8)
    vy_range: tuple[float, float] = (0.0, 0.0)
    class_type: type[CommandTerm] = WorldForwardVelocityCommand



class WorldOmniVelocityCommand(WorldForwardVelocityCommand):
    """世界系全方向速度指令：随机速度大小 + 随机方向角。

    指令形状仍为 (num_envs, 3)：[world_vx, world_vy, 0]。
    用于平地教师学习向任意方向移动，而非只会沿世界 +x 前进。
    """

    cfg: WorldOmniVelocityCommandCfg

    def _resample_command(self, env_ids):
        speed = self.cfg.speed_range[0] + (
            self.cfg.speed_range[1] - self.cfg.speed_range[0]
        ) * torch.rand(len(env_ids), device=self.device)
        heading = self.cfg.heading_range[0] + (
            self.cfg.heading_range[1] - self.cfg.heading_range[0]
        ) * torch.rand(len(env_ids), device=self.device)
        self._cmd[env_ids, 0] = speed * torch.cos(heading)
        self._cmd[env_ids, 1] = speed * torch.sin(heading)
        self._cmd[env_ids, 2] = 0.0


@configclass
class WorldOmniVelocityCommandCfg(WorldForwardVelocityCommandCfg):
    speed_range: tuple[float, float] = (0.2, 0.8)
    heading_range: tuple[float, float] = (-math.pi, math.pi)
    class_type: type[CommandTerm] = WorldOmniVelocityCommand



class CrawlSupervisorHeightCommand(UniformHeightCommand):
    """按平板位置给教师 height_command 的 supervisor（特权）。

    进入平板接近区 -> low_target，完全通过 -> high_target。
    这个高度指令只给教师/监督器使用，后续深度 student 不观察它。
    """

    cfg: CrawlSupervisorHeightCommandCfg

    def __init__(self, cfg: CrawlSupervisorHeightCommandCfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]

    def _compute_targets(self) -> torch.Tensor:
        bounds = getattr(self._env.cfg, "overhead_plate_bounds", None)
        if bounds is None:
            return torch.full((self.num_envs,), self.cfg.high_target, device=self.device)
        x_min, x_max, _, _, _ = bounds
        pos = self.robot.data.root_pos_w - self._env.scene.env_origins
        robot_x = pos[:, 0]
        in_zone = (robot_x > x_min - self.cfg.approach_distance) & (
            robot_x < x_max + self.cfg.exit_margin
        )
        return torch.where(
            in_zone,
            torch.full_like(robot_x, self.cfg.low_target),
            torch.full_like(robot_x, self.cfg.high_target),
        )

    def _resample_command(self, env_ids):
        self._update_command()

    def _update_command(self):
        self._cmd[:, 0] = self._compute_targets()


@configclass
class CrawlSupervisorHeightCommandCfg(UniformHeightCommandCfg):
    low_target: float = 0.25
    high_target: float = 0.35
    approach_distance: float = 1.0
    exit_margin: float = 0.6
    class_type: type[CommandTerm] = CrawlSupervisorHeightCommand
