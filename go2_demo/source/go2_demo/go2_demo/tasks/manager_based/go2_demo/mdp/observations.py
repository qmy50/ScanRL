from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

__all__ = ["base_root_pos"]


def base_root_pos(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Root position relative to the environment origin, expressed in the asset's root frame.

    对应实机上可获取的"自身 xyz 位置"：里程计/动捕给出的自起点以来的位移，投影到机体坐标系。
    不用世界系是因为本环境 reset 时 yaw 随机（±3.14），世界系位置在不同初始朝向下不可比。
    """
    asset = env.scene[asset_cfg.name]
    return quat_apply_inverse(asset.data.root_quat_w, asset.data.root_pos_w - env.scene.env_origins)
