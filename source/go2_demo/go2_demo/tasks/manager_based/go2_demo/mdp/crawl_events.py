"""Event terms for randomizing the crawl plate thickness while keeping its bottom fixed."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch
from pxr import Gf, Sdf, UsdGeom, Vt

import isaaclab.sim as sim_utils
from isaaclab.sim.utils.stage import get_current_stage

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _env_index(path: str) -> int:
    m = re.search(r"/env_(\d+)/", path)
    return int(m.group(1)) if m else 0


def randomize_crawl_plate_thickness(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_name: str = "crawl_plate",
    thickness_range: tuple[float, float] = (0.04, 0.15),
) -> None:
    """Randomize plate thickness per env at prestartup (unit cuboid scaled in Z).

    Must run before simulation starts because changing USD scale after physics
    parsing is not reliable. The resulting thickness is stored on
    ``env._crawl_plate_thickness`` for the startup bottom-alignment event.
    """
    if env.sim.is_playing():
        raise RuntimeError("randomize_crawl_plate_thickness must run before simulation starts")

    asset = env.scene[asset_name]
    prim_paths = sorted(sim_utils.find_matching_prim_paths(asset.cfg.prim_path), key=_env_index)
    num_envs = env.num_envs
    if len(prim_paths) != num_envs:
        raise RuntimeError(f"Expected {num_envs} crawl plate prims, found {len(prim_paths)}")

    lo, hi = float(thickness_range[0]), float(thickness_range[1])
    thickness = torch.empty(num_envs, device="cpu").uniform_(lo, hi)
    env._crawl_plate_thickness = thickness.to(env.device)

    stage = get_current_stage()
    with Sdf.ChangeBlock():
        for i, prim_path in enumerate(prim_paths):
            prim_spec = Sdf.CreatePrimInLayer(stage.GetRootLayer(), prim_path)
            scale_spec = prim_spec.GetAttributeAtPath(prim_path + ".xformOp:scale")
            has_scale_attr = scale_spec is not None
            if not has_scale_attr:
                scale_spec = Sdf.AttributeSpec(
                    prim_spec, prim_path + ".xformOp:scale", Sdf.ValueTypeNames.Double3
                )
            scale_spec.default = Gf.Vec3f(1.0, 1.0, float(thickness[i]))
            if not has_scale_attr:
                op_order_spec = prim_spec.GetAttributeAtPath(prim_path + ".xformOpOrder")
                if op_order_spec is None:
                    op_order_spec = Sdf.AttributeSpec(
                        prim_spec, UsdGeom.Tokens.xformOpOrder, Sdf.ValueTypeNames.TokenArray
                    )
                op_order_spec.default = Vt.TokenArray(
                    ["xformOp:translate", "xformOp:orient", "xformOp:scale"]
                )
    print(
        f"[crawl_events] plate thickness randomized per env: min={float(thickness.min()):.3f} "
        f"max={float(thickness.max()):.3f} mean={float(thickness.mean()):.3f}",
        flush=True,
    )


def align_crawl_plate_bottom(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_name: str = "crawl_plate",
    bottom_height: float = 0.34,
    plate_x: float = 1.5,
    plate_y: float = 0.0,
) -> None:
    """Place the kinematic plate so its bottom stays at bottom_height after scaling."""
    asset = env.scene[asset_name]
    thickness = getattr(env, "_crawl_plate_thickness", None)
    if thickness is None:
        raise RuntimeError("randomize_crawl_plate_thickness did not run before startup alignment")
    if env_ids is None:
        ids = torch.arange(env.num_envs, device=env.device)
    else:
        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)

    pose = torch.zeros((len(ids), 7), device=env.device, dtype=torch.float32)
    origins = env.scene.env_origins[ids]
    pose[:, 0] = origins[:, 0] + plate_x
    pose[:, 1] = origins[:, 1] + plate_y
    pose[:, 2] = origins[:, 2] + bottom_height + 0.5 * thickness[ids]
    pose[:, 3] = 1.0  # wxyz identity quaternion
    asset.write_root_pose_to_sim(pose, env_ids=ids)
    print(
        f"[crawl_events] plate bottom fixed at {bottom_height:.3f} m; "
        f"center z range [{float(pose[:, 2].min()):.3f}, {float(pose[:, 2].max()):.3f}]",
        flush=True,
    )
