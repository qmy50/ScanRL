"""Allow InteractiveSceneCfg.env_spacing to be an (x_spacing, y_spacing) tuple.

Isaac Lab 0.54 / GridCloner only accepts a scalar spacing.  This module patches
GridCloner.get_clone_transforms and TerrainImporter._compute_env_origins_grid so
that a 2-tuple spacing is interpreted as independent X and Y grid spacings.
Scalar spacing still falls through to the original implementations.
"""

from __future__ import annotations

import numpy as np
import torch
from pxr import Gf, UsdGeom

_INSTALLED = False


def install_xy_env_spacing() -> None:
    global _INSTALLED
    if _INSTALLED:
        return

    from isaacsim.core.cloner import GridCloner
    from isaaclab.terrains.terrain_importer import TerrainImporter

    if not getattr(GridCloner.get_clone_transforms, "_xy_spacing_patch", False):
        _orig_grid = GridCloner.get_clone_transforms

        def _get_clone_transforms(self, num_clones, position_offsets=None, orientation_offsets=None):
            spacing = getattr(self, "_spacing", None)
            if not isinstance(spacing, (tuple, list)):
                return _orig_grid(self, num_clones, position_offsets, orientation_offsets)

            if position_offsets is not None:
                if len(position_offsets) != num_clones:
                    raise ValueError("Dimension mismatch between position_offsets and prim_paths!")
                if isinstance(position_offsets, torch.Tensor):
                    position_offsets = position_offsets.detach().cpu().numpy()
                elif not isinstance(position_offsets, np.ndarray):
                    position_offsets = np.asarray(position_offsets)
            if orientation_offsets is not None:
                if len(orientation_offsets) != num_clones:
                    raise ValueError("Dimension mismatch between orientation_offsets and prim_paths!")
                if isinstance(orientation_offsets, torch.Tensor):
                    orientation_offsets = orientation_offsets.detach().cpu().numpy()
                elif not isinstance(orientation_offsets, np.ndarray):
                    orientation_offsets = np.asarray(orientation_offsets)

            if self._positions is not None and self._orientations is not None:
                return self._positions, self._orientations

            sx, sy = float(spacing[0]), float(spacing[1])
            self._num_per_row = int(np.sqrt(num_clones)) if self._num_per_row == -1 else self._num_per_row
            num_rows = int(np.ceil(num_clones / self._num_per_row))
            num_cols = int(np.ceil(num_clones / num_rows))
            row_offset = 0.5 * sx * (num_rows - 1)
            col_offset = 0.5 * sy * (num_cols - 1)

            positions = []
            orientations = []
            up_axis = UsdGeom.GetStageUpAxis(self._stage)
            for i in range(num_clones):
                row = i // num_cols
                col = i % num_cols
                x = row_offset - row * sx
                y = col * sy - col_offset
                position = [x, y, 0] if up_axis == UsdGeom.Tokens.z else [x, 0, y]
                orientation = Gf.Quatd.GetIdentity()
                if position_offsets is not None:
                    translation = position_offsets[i] + position
                else:
                    translation = position
                if orientation_offsets is not None:
                    orientation = (
                        Gf.Quatd(orientation_offsets[i][0].item(), Gf.Vec3d(orientation_offsets[i][1:].tolist()))
                        * orientation
                    )
                orientation = [
                    orientation.GetReal(),
                    orientation.GetImaginary()[0],
                    orientation.GetImaginary()[1],
                    orientation.GetImaginary()[2],
                ]
                positions.append(translation)
                orientations.append(orientation)

            self._positions = positions
            self._orientations = orientations
            return positions, orientations

        _get_clone_transforms._xy_spacing_patch = True
        GridCloner.get_clone_transforms = _get_clone_transforms

    if not getattr(TerrainImporter._compute_env_origins_grid, "_xy_spacing_patch", False):
        _orig_terrain = TerrainImporter._compute_env_origins_grid

        def _compute_env_origins_grid(self, num_envs, env_spacing):
            if not isinstance(env_spacing, (tuple, list)):
                return _orig_terrain(self, num_envs, env_spacing)
            sx, sy = float(env_spacing[0]), float(env_spacing[1])
            env_origins = torch.zeros(num_envs, 3, device=self.device)
            num_per_row = int(np.sqrt(num_envs))
            num_rows = int(np.ceil(num_envs / num_per_row))
            num_cols = int(np.ceil(num_envs / num_rows))
            ii, jj = torch.meshgrid(
                torch.arange(num_rows, device=self.device),
                torch.arange(num_cols, device=self.device),
                indexing="ij",
            )
            env_origins[:, 0] = -(ii.flatten()[:num_envs] - (num_rows - 1) / 2) * sx
            env_origins[:, 1] = (jj.flatten()[:num_envs] - (num_cols - 1) / 2) * sy
            env_origins[:, 2] = 0.0
            return env_origins

        _compute_env_origins_grid._xy_spacing_patch = True
        TerrainImporter._compute_env_origins_grid = _compute_env_origins_grid

    _INSTALLED = True
