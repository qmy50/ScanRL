# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    return torch.sum(torch.square(joint_pos - target), dim=1)


def energy_new_actual(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sigma_lin: float = 1000.0,
    sigma_ang: float = 500.0,
    clip_lin: float = 0.2,
    clip_ang: float = 0.2,
) -> torch.Tensor:
    """Energy regularization reward from joint mechanical power normalized by base speed."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel
    joint_torque = asset.data.applied_torque
    energy = torch.sum(torch.abs(joint_vel * joint_torque), dim=1)

    base_lin_vel_x = asset.data.root_lin_vel_b[:, 0]
    base_ang_vel_z = asset.data.root_ang_vel_b[:, 2]
    denom = (
        sigma_lin * torch.clamp(torch.abs(base_lin_vel_x), min=clip_lin)
        + sigma_ang * torch.clamp(torch.abs(base_ang_vel_z), min=clip_ang)
    )
    return torch.exp(-energy / denom)


def track_base_height_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """跟踪基座高度指令的 exp 形式奖励。

    平地版本：地形是 plane（原点 z=0），世界系 root z 即离地高度，与指令同坐标系直接比较。
    粗糙地形不适用——需要用 height_scanner 的 ray_hits 均值换算成离地高度后再比。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    z = asset.data.root_pos_w[:, 2]
    h_cmd = env.command_manager.get_term(command_name).command[:, 0]
    return torch.exp(-((z - h_cmd) ** 2) / std**2)


def track_base_height_target_exp(
    env: ManagerBasedRLEnv,
    target: float,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """跟踪固定目标基座高度的 exp 奖励（不依赖 height_command 指令项）。"""
    asset: Articulation = env.scene[asset_cfg.name]
    z = asset.data.root_pos_w[:, 2]
    return torch.exp(-((z - target) ** 2) / std**2)


def track_world_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """跟踪世界系平面速度指令（Parkour Go1 的 tracking_world_vel）。"""
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_term(command_name).command[:, :2]
    vel_w = asset.data.root_lin_vel_w[:, :2]
    error = torch.sum(torch.square(cmd - vel_w), dim=1)
    return torch.exp(-error / std**2)


def yaw_abs(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """惩罚 world yaw 偏离 0（朝向世界 +x）。"""
    asset: Articulation = env.scene[asset_cfg.name]
    yaw = euler_xyz_from_quat(asset.data.root_quat_w)[2]
    return torch.abs(wrap_to_pi(yaw))


def lin_pos_y(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """惩罚环境系横向位置偏移，保持赛道中心。"""
    asset: Articulation = env.scene[asset_cfg.name]
    y = (asset.data.root_pos_w - env.scene.env_origins)[:, 1]
    return torch.abs(y)


def track_crawl_height_exp(
    env: ManagerBasedRLEnv,
    low_target: float = 0.25,
    high_target: float = 0.32,
    std: float = 0.06,
    approach_distance: float = 1.0,
    exit_margin: float = 0.6,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """钻洞任务的分段高度目标奖励。

    机器人接近/位于悬空平板下方时目标为 low_target，完全通过平板后目标回到 high_target。
    目标只用于 reward，不作为 policy 观测；policy 需要从 overhead clearance 图自行判断。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    z = asset.data.root_pos_w[:, 2]
    bounds = getattr(env.cfg, "overhead_plate_bounds", None)

    if bounds is None:
        target = torch.full_like(z, high_target)
    else:
        x_min, x_max, _y_min, _y_max, _plate_bottom = bounds
        robot_x = asset.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
        in_crouch_zone = (robot_x > x_min - approach_distance) & (robot_x < x_max + exit_margin)
        target = torch.where(
            in_crouch_zone,
            torch.full_like(z, low_target),
            torch.full_like(z, high_target),
        )

    return torch.exp(-((z - target) ** 2) / std**2)


class action_smoothness_2(ManagerTermBase):
    """Penalize the second-order finite difference of policy actions."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev_prev_action = torch.zeros_like(env.action_manager.action)
        self._history_length = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._prev_prev_action[env_ids] = 0.0
        self._history_length[env_ids] = 0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        second_difference = (
            env.action_manager.action
            - 2.0 * env.action_manager.prev_action
            + self._prev_prev_action
        )
        penalty = torch.sum(torch.square(second_difference), dim=1)
        valid_history = self._history_length >= 2

        self._prev_prev_action.copy_(env.action_manager.prev_action)
        self._history_length.add_(1).clamp_(max=2)

        return penalty * valid_history.float()


def feet_slip(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize foot horizontal velocity while the foot is in contact."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    feet_vel_xy = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    return torch.sum(contacts * torch.sum(torch.square(feet_vel_xy), dim=-1), dim=1)
