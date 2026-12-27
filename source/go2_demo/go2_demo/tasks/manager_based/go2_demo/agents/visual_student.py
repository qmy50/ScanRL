"""Visual GRU student for Go2 depth-camera distillation / DAgger.

This module is self-contained and depends only on torch and rsl_rl's MLP.
It is intentionally independent of the old Parkour rsl_rl fork.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.networks import MLP

__all__ = ["DepthEncoder", "VisualGRUStudent"]


class DepthEncoder(nn.Module):
    """Small convolutional encoder for 48x64 single-channel depth images."""

    def __init__(
        self,
        image_shape: tuple[int, int, int] = (1, 48, 64),
        latent_dim: int = 128,
    ) -> None:
        super().__init__()
        c, h, w = image_shape
        self.conv = nn.Sequential(
            nn.Conv2d(c, 16, kernel_size=5, stride=1),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=4, stride=1),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, stride=1),
            nn.LeakyReLU(0.1),
        )
        with torch.no_grad():
            flat_dim = self.conv(torch.zeros(1, c, h, w)).flatten(1).shape[1]
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, latent_dim),
            nn.LeakyReLU(0.1),
        )
        self.latent_dim = latent_dim

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(depth))


class VisualGRUStudent(nn.Module):
    """Deterministic visual recurrent policy used for DAgger data collection.

    Inputs:
        proprio: (N, 61), AER student observations without height_command and base_root_pos
        depth:   (N, 1, 48, 64), near=1/far=0 normalized depth

    Output:
        action mean (N, 12); the GRU hidden state is kept internally.
    """

    def __init__(
        self,
        proprio_dim: int = 61,
        depth_shape: tuple[int, int, int] = (1, 48, 64),
        action_dim: int = 12,
        visual_latent_dim: int = 128,
        rnn_hidden_dim: int = 256,
        rnn_num_layers: int = 1,
        actor_hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.proprio_dim = proprio_dim
        self.depth_shape = tuple(depth_shape)
        self.action_dim = action_dim
        self.visual_latent_dim = visual_latent_dim
        self.rnn_hidden_dim = rnn_hidden_dim
        self.rnn_num_layers = rnn_num_layers

        self.depth_encoder = DepthEncoder(self.depth_shape, visual_latent_dim)
        self.gru = nn.GRU(
            input_size=proprio_dim + visual_latent_dim,
            hidden_size=rnn_hidden_dim,
            num_layers=rnn_num_layers,
            batch_first=False,
        )
        self.actor = MLP(
            input_dim=rnn_hidden_dim,
            output_dim=action_dim,
            hidden_dims=actor_hidden_dims,
            activation=activation,
        )
        self.hidden = None  # (num_layers, num_envs, rnn_hidden_dim)

    @property
    def hidden_state(self):
        return self.hidden

    def reset(self, dones: torch.Tensor | None = None) -> None:
        if self.hidden is None:
            return
        if dones is None:
            self.hidden = None
        else:
            mask = dones.to(dtype=torch.bool)
            if mask.any():
                self.hidden = self.hidden.clone()
                self.hidden[:, mask, :] = 0.0

    def detach_hidden(self) -> None:
        if self.hidden is not None:
            self.hidden = self.hidden.detach()

    def _check_depth(self, depth: torch.Tensor) -> torch.Tensor:
        if depth.ndim == 3:
            depth = depth.unsqueeze(1)
        elif depth.ndim == 4 and depth.shape[-1] == 1 and depth.shape[1] != 1:
            depth = depth.permute(0, 3, 1, 2)
        if depth.ndim != 4:
            raise ValueError(f"Expected depth (N,C,H,W), got {tuple(depth.shape)}")
        return depth

    def encode(self, proprio: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        depth = self._check_depth(depth)
        visual_latent = self.depth_encoder(depth)
        return torch.cat([proprio, visual_latent], dim=-1)

    def act_inference(
        self,
        proprio: torch.Tensor,
        depth: torch.Tensor,
        update_hidden: bool = True,
        hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return deterministic action mean (N, 12) and update internal hidden."""
        n = proprio.shape[0]
        h = self.hidden if hidden is None else hidden
        if h is not None and h.shape[1] != n:
            h = None
        x = self.encode(proprio, depth).unsqueeze(0)  # (1,N,input)
        out, h_new = self.gru(x, h)
        if update_hidden:
            self.hidden = h_new
        return self.actor(out.squeeze(0))

    def sequence_features(
        self,
        proprio_seq: torch.Tensor,
        depth_seq: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Shared GRU features for the action and training-only height heads.

        Args:
            proprio_seq: (T, N, 61)
            depth_seq:   (T, N, 1, 48, 64)
            hidden:      optional (L, N, H)

        Returns:
            features: (T, N, H), final hidden (L, N, H)
        """
        t, n = proprio_seq.shape[:2]
        if depth_seq.ndim == 5:
            depth_flat = depth_seq.reshape(t * n, *depth_seq.shape[2:])
        elif depth_seq.ndim == 4:
            depth_flat = depth_seq.reshape(t * n, *depth_seq.shape[2:]).unsqueeze(1)
        else:
            raise ValueError(f"Expected depth_seq (T,N,C,H,W), got {tuple(depth_seq.shape)}")
        x = self.encode(proprio_seq.reshape(t * n, -1), depth_flat).reshape(t, n, -1)
        return self.gru(x, hidden)

    def forward_sequence(
        self,
        proprio_seq: torch.Tensor,
        depth_seq: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the action sequence and final hidden state."""
        out, h_new = self.sequence_features(proprio_seq, depth_seq, hidden)
        return self.actor(out), h_new
