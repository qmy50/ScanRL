#!/usr/bin/env python3
"""Play a trained VisualGRUStudent (depth + proprio) in the no-wall crawl env."""

from __future__ import annotations

import argparse
import os

import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play trained Go2 visual GRU student")
parser.add_argument("--task", type=str, default="Go2-velocity-aer-crawl-dagger-v0")
parser.add_argument(
    "--checkpoint",
    type=str,
    default="/workspace/go2_demo/student_ckpt/dagger_r5/model_final.pt",
)
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--device", type=str, default="cuda:0")
parser.add_argument("--headless", action="store_true", help="Run without GUI (for testing).")
parser.add_argument("--max_steps", type=int, default=0, help="Stop after N steps; 0 = infinite.")
args = parser.parse_args()

# Cameras are required for the depth observation.
app = AppLauncher(headless=args.headless, enable_cameras=True).app

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import go2_demo.tasks  # noqa: F401
from go2_demo.tasks.manager_based.go2_demo.agents.visual_student import VisualGRUStudent


def main() -> None:
    torch.manual_seed(args.seed)
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    env = gym.make(args.task, cfg=cfg)
    obs, _ = env.reset()
    device = env.unwrapped.device

    student = VisualGRUStudent(
        proprio_dim=obs["student"].shape[-1],
        depth_shape=tuple(obs["depth"].shape[1:]),
        action_dim=12,
    ).to(device).eval()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    student.load_state_dict(ckpt.get("model_state_dict", ckpt))
    student.reset()
    print(
        f"[PLAY] task={args.task} num_envs={args.num_envs} "
        f"checkpoint={args.checkpoint}",
        flush=True,
    )

    step = 0
    robot = env.unwrapped.scene["robot"]
    while app.is_running():
        with torch.inference_mode():
            actions = student.act_inference(obs["student"], obs["depth"])
            obs, _, term, trunc, _ = env.step(actions)
            done = (term | trunc).to(torch.bool)
            student.reset(done)

        step += 1
        if step % 100 == 0:
            pos = robot.data.root_pos_w - env.unwrapped.scene.env_origins
            print(
                f"[PLAY] step={step} x={float(pos[0,0]):.2f} "
                f"z={float(robot.data.root_pos_w[0,2]):.2f}",
                flush=True,
            )
        if args.max_steps and step >= args.max_steps:
            break

    env.close()
    app.close()


if __name__ == "__main__":
    main()
