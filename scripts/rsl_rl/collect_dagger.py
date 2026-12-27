#!/usr/bin/env python3
"""Collect DAgger shard for the Go2 depth student.

Teacher: 252-dim AER MLP from height_two_turn_distill/model_4999.pt
Student: VisualGRUStudent (61 proprio + 48x64 depth + GRU)

For each transition:
  - teacher action is always computed from the privileged obs and stored as label
  - executed action = teacher with probability beta, otherwise current student
  - student hidden state is updated every step with the student observation,
    and reset on episode boundaries.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random

import numpy as np
import torch

from isaaclab.app import AppLauncher

# Parse arguments before launching the simulator.
parser = argparse.ArgumentParser(description="Collect DAgger data for Go2 visual student")
parser.add_argument("--task", type=str, default="Go2-velocity-aer-crawl-dagger-v0")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--num_steps", type=int, default=200, help="Policy steps per env (50 Hz).")
parser.add_argument("--beta", type=float, default=1.0, help="Probability of executing teacher action.")
parser.add_argument("--student_noise", type=float, default=0.0, help="Gaussian std added to student action when student drives.")
parser.add_argument("--save_dir", type=str, default="/workspace/go2_demo/dagger_data")
parser.add_argument("--prefix", type=str, default="dagger_shard")
parser.add_argument(
    "--teacher_checkpoint",
    type=str,
    default="/workspace/go2_demo/logs/rsl_rl/go2_demo/2026-12-25_10-43-24_height_two_turn_distill/model_4999.pt",
)
parser.add_argument("--student_checkpoint", type=str, default=None)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--device", type=str, default="cuda:0")
args = parser.parse_args()

# Enable cameras for the depth camera sensor.
app = AppLauncher(headless=True, enable_cameras=True).app

import gymnasium as gym
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from rsl_rl.networks import MLP

import go2_demo.tasks  # noqa: F401
from go2_demo.tasks.manager_based.go2_demo.agents.visual_student import VisualGRUStudent


def load_teacher(path: str, obs_dim: int, action_dim: int, device: str) -> MLP:
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = state.get("model_state_dict", state)
    if any(k.startswith("teacher.") for k in state):
        prefix = "teacher."
    elif any(k.startswith("actor.") for k in state):
        prefix = "actor."
    else:
        raise ValueError(f"Unknown teacher checkpoint key format: {list(state.keys())[:5]}")
    weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    teacher = MLP(obs_dim, action_dim, [512, 256, 128], "elu")
    teacher.load_state_dict(weights)
    teacher = teacher.to(device).eval()
    return teacher


def main() -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    env = gym.make(args.task, cfg=cfg)
    obs, _ = env.reset()

    device = env.unwrapped.device
    num_envs = env.unwrapped.num_envs

    policy_obs = obs["policy"]
    student_obs = obs["student"]
    depth_obs = obs["depth"]
    print("[INFO] observation groups:", {k: tuple(v.shape) for k, v in obs.items()}, flush=True)

    teacher = load_teacher(args.teacher_checkpoint, policy_obs.shape[-1], 12, device)
    student = VisualGRUStudent(
        proprio_dim=student_obs.shape[-1],
        depth_shape=tuple(depth_obs.shape[1:]),
        action_dim=12,
    ).to(device).eval()
    if args.student_checkpoint is not None:
        ckpt = torch.load(args.student_checkpoint, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        student.load_state_dict(state)
        print(f"[INFO] loaded student checkpoint: {args.student_checkpoint}", flush=True)
    elif args.beta < 1.0:
        print("[WARN] beta < 1.0 but no --student_checkpoint; using randomly initialized student", flush=True)

    os.makedirs(args.save_dir, exist_ok=True)
    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = os.path.join(args.save_dir, f"{args.prefix}_{timestamp}")
    npz_path = base + ".npz"
    json_path = base + ".json"

    # Step-major flattened storage.
    bufs = {
        "proprio": [],
        "depth": [],
        "teacher_action": [],
        "exec_action": [],
        "done": [],
        "episode_id": [],
        "height_command": [],
        "used_teacher": [],
    }
    episode_id = torch.zeros(num_envs, dtype=torch.int32, device=device)

    with torch.no_grad():
        for step in range(args.num_steps):
            policy_obs = obs["policy"]
            student_obs = obs["student"]
            depth_obs = obs["depth"]  # (N, 1, 48, 64)
            teacher_action = teacher(policy_obs)
            hcmd = env.unwrapped.command_manager.get_term("height_command").command[:, 0]

            if args.beta < 1.0:
                student_action = student.act_inference(student_obs, depth_obs)
                if args.student_noise > 0.0:
                    student_action = student_action + args.student_noise * torch.randn_like(student_action)
                use_teacher = torch.rand(num_envs, device=device) < args.beta
                exec_action = torch.where(use_teacher[:, None], teacher_action, student_action)
            else:
                use_teacher = torch.ones(num_envs, dtype=torch.bool, device=device)
                exec_action = teacher_action

            # Store the observation/action pair before stepping the environment.
            bufs["proprio"].append(student_obs.detach().cpu().numpy().astype(np.float32))
            depth_u8 = (depth_obs.detach().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
            bufs["depth"].append(depth_u8)
            bufs["teacher_action"].append(teacher_action.detach().cpu().numpy().astype(np.float32))
            bufs["exec_action"].append(exec_action.detach().cpu().numpy().astype(np.float32))
            bufs["height_command"].append(hcmd.detach().cpu().numpy().astype(np.float32))
            bufs["used_teacher"].append(use_teacher.detach().cpu().numpy().astype(np.bool_))
            bufs["episode_id"].append(episode_id.detach().cpu().numpy().astype(np.int32))

            obs, _, term, trunc, _ = env.step(exec_action)
            done = (term | trunc).to(torch.bool)
            bufs["done"].append(done.detach().cpu().numpy().astype(np.bool_))
            episode_id = episode_id + done.to(torch.int32)
            if args.beta < 1.0:
                student.reset(done)

            if (step + 1) % 50 == 0 or step == args.num_steps - 1:
                print(f"[INFO] step {step + 1}/{args.num_steps}", flush=True)

    # Concatenate step-major, then reshape to (T, N, ...). Keep flattened order in file
    # plus metadata so the trainer can reshape trivially.
    data = {}
    for k, chunks in bufs.items():
        data[k] = np.concatenate(chunks, axis=0)  # (T*N, ...)
    np.savez_compressed(npz_path, **data)
    meta = {
        "task": args.task,
        "num_envs": num_envs,
        "num_steps": args.num_steps,
        "transitions": int(args.num_envs * args.num_steps),
        "proprio_dim": int(student_obs.shape[-1]),
        "depth_shape": list(depth_obs.shape[1:]),
        "depth_scale": 255.0,
        "depth_note": "uint8; normalized depth = depth/255; 1=near, 0=far/over-range",
        "action_dim": 12,
        "beta": args.beta,
        "student_noise": args.student_noise,
        "used_teacher_fraction": float(data["used_teacher"].mean()),
        "episode_count": int(data["done"].sum()),
        "teacher_checkpoint": args.teacher_checkpoint,
        "student_checkpoint": args.student_checkpoint,
        "seed": args.seed,
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)
    print("[DONE] saved:", npz_path, flush=True)
    print("[DONE] meta :", json_path, flush=True)
    print("[DONE] summary:", json.dumps(meta, indent=2), flush=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
