from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse, wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

__all__ = [
    "base_root_pos",
    "overhead_clearance_scan",
    "base_pose",
    "crawl_obstacle_info",
    "sidewall_distance",
    "forward_depth",
]


def base_root_pos(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root position relative to the environment origin, expressed in the asset's root frame.

    对应实机上可获取的"自身 xyz 位置"：里程计/动捕给出的自起点以来的位移，投影到机体坐标系。
    不用世界系是因为本环境 reset 时 yaw 随机（±3.14），世界系位置在不同初始朝向下不可比。
    """
    asset = env.scene[asset_cfg.name]
    return quat_apply_inverse(asset.data.root_quat_w, asset.data.root_pos_w - env.scene.env_origins)


def overhead_clearance_scan(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    grid_x: tuple[float, float] = (-0.4, 2.0),
    grid_y: tuple[float, float] = (-0.8, 0.8),
    num_x: int = 17,
    num_y: int = 11,
    clear_value: float = 1.0,
) -> torch.Tensor:
    """头顶净空特权图，shape (num_envs, 187)，对应 17×11 的前向网格。

    这不是物理 raycast，而是基于当前场景已知悬空平板几何生成的 oracle 净空图：
    网格点落在平板投影内时为平板下沿高度（0.32 m），否则为 clear_value。
    平地任务没有 overhead_plate_bounds，返回全 1.0（全 clear）。

    用 17×11 是为了保持教师 252 维（65 本体 + 187 净空）不变，学生仍为 65 维，
    蒸馏网络维度无需修改。
    """
    asset = env.scene[asset_cfg.name]
    bounds = getattr(env.cfg, "overhead_plate_bounds", None)
    num_envs = env.num_envs
    num_rays = num_x * num_y

    if bounds is None:
        return torch.full((num_envs, num_rays), clear_value, device=env.device)

    x_min, x_max, y_min, y_max, plate_bottom = bounds
    xs = torch.linspace(grid_x[0], grid_x[1], num_x, device=env.device)
    ys = torch.linspace(grid_y[0], grid_y[1], num_y, device=env.device)
    local_x, local_y = torch.meshgrid(xs, ys, indexing="ij")
    local_x = local_x.reshape(-1)
    local_y = local_y.reshape(-1)

    yaw = asset.data.heading_w
    cos_yaw = torch.cos(yaw).unsqueeze(1)
    sin_yaw = torch.sin(yaw).unsqueeze(1)
    root_xy = asset.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    world_x = root_xy[:, 0:1] + cos_yaw * local_x - sin_yaw * local_y
    world_y = root_xy[:, 1:2] + sin_yaw * local_x + cos_yaw * local_y

    under_plate = (
        (world_x >= x_min)
        & (world_x <= x_max)
        & (world_y >= y_min)
        & (world_y <= y_max)
    )
    values = torch.full((num_envs, num_rays), clear_value, device=env.device)
    return torch.where(under_plate, torch.full_like(values, float(plate_bottom)), values)


def base_pose(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """环境系位姿：xyz + roll/pitch/yaw，shape (num_envs, 6)。"""
    asset = env.scene[asset_cfg.name]
    pos = asset.data.root_pos_w - env.scene.env_origins
    roll, pitch, yaw = euler_xyz_from_quat(asset.data.root_quat_w)
    return torch.cat(
        [pos, torch.stack([wrap_to_pi(roll), wrap_to_pi(pitch), wrap_to_pi(yaw)], dim=-1)],
        dim=-1,
    )


def crawl_obstacle_info(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """简化的 engaging_block：平板前沿距离、净空、是否在板下、板长，shape (num_envs, 4)。"""
    asset = env.scene[asset_cfg.name]
    bounds = getattr(env.cfg, "overhead_plate_bounds", None)
    num_envs = env.num_envs
    if bounds is None:
        return torch.stack(
            [
                torch.full((num_envs,), 10.0, device=env.device),
                torch.full((num_envs,), 1.0, device=env.device),
                torch.zeros(num_envs, device=env.device),
                torch.zeros(num_envs, device=env.device),
            ],
            dim=-1,
        )

    x_min, x_max, y_min, y_max, plate_bottom = bounds
    pos = asset.data.root_pos_w - env.scene.env_origins
    robot_x, robot_y = pos[:, 0], pos[:, 1]
    distance = x_min - robot_x
    under_plate = (
        (robot_x >= x_min) & (robot_x <= x_max) & (robot_y >= y_min) & (robot_y <= y_max)
    ).to(torch.float32)
    return torch.stack(
        [
            distance,
            torch.full_like(distance, float(plate_bottom)),
            under_plate,
            torch.full_like(distance, float(x_max - x_min)),
        ],
        dim=-1,
    )


def sidewall_distance(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """左右侧墙距离，shape (num_envs, 2)。"""
    asset = env.scene[asset_cfg.name]
    half_width = float(getattr(env.cfg, "sidewall_half_width", 1.55))
    robot_y = (asset.data.root_pos_w - env.scene.env_origins)[:, 1]
    return torch.stack([half_width - robot_y, half_width + robot_y], dim=-1)


def forward_depth(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("forward_camera"),
    depth_max: float = 2.5,
) -> torch.Tensor:
    """前置相机深度图，归一化并转换为 (N, 1, H, W)。

    返回 1 表示很近，0 表示超过 depth_max / 无效值；方便 CNN 和可视化。
    """
    camera = env.scene.sensors[sensor_cfg.name]
    depth = camera.data.output["distance_to_image_plane"]  # (N, H, W, 1)
    depth = torch.nan_to_num(depth, nan=depth_max, posinf=depth_max, neginf=0.0)
    depth = (depth / depth_max).clamp(0.0, 1.0)
    depth = 1.0 - depth
    return depth.permute(0, 3, 1, 2).contiguous()
