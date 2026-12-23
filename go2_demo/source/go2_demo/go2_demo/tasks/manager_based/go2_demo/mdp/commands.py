from __future__ import annotations

from dataclasses import MISSING

import torch

from isaaclab.envs.mdp import UniformVelocityCommandCfg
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
