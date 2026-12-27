#!/usr/bin/env python3
"""Offline BC/DAgger training for the Go2 visual GRU student.

References Parkour's pure-distillation TPPO (using_ppo=False, distill_target=l1):
  - labels are always teacher actions
  - no PPO/critic/reward is used
  - L1 loss on deterministic action means
  - sequences are trained with GRU BPTT and hidden reset at episode boundaries

Differences from Parkour's old rsl_rl:
  - our dataset is a set of .npz shards from collect_dagger.py
  - student is VisualGRUStudent (depth CNN + proprio + GRU)
  - height_command supervises a separate training-only binary classifier
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

# Load the visual student file directly so this offline training script does not
# trigger go2_demo.tasks.__init__ (which imports Isaac Sim / pxr).
import importlib.util
_visual_path = os.path.join(
    os.path.dirname(__file__), "..", "..", "source", "go2_demo", "go2_demo",
    "tasks", "manager_based", "go2_demo", "agents", "visual_student.py",
)
_spec = importlib.util.spec_from_file_location("visual_student", os.path.abspath(_visual_path))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
VisualGRUStudent = _mod.VisualGRUStudent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="/workspace/go2_demo/dagger_data")
    p.add_argument("--pattern", type=str, default="*.npz")
    p.add_argument("--save_dir", type=str, default="/workspace/go2_demo/student_ckpt")
    p.add_argument("--iterations", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--burn_in", type=int, default=96)
    p.add_argument("--height_loss_coef", type=float, default=0.2)
    p.add_argument("--height_transition_weight", type=float, default=4.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--val_ratio", type=float, default=0.05)
    p.add_argument("--save_interval", type=int, default=500)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--loss", type=str, default="l1", choices=["l1", "huber"])
    p.add_argument("--drop-proprio-indices", type=str, default="",
                   help="Optional comma/range list of proprio indices to drop, e.g. '3:6' "
                        "for old 64-dim shards whose indices 3:6 are base_root_pos.")
    return p.parse_args()


def parse_drop_indices(text: str) -> tuple[int, ...]:
    if not text:
        return ()
    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            a, b = part.split(":", 1)
            out.extend(range(int(a), int(b)))
        else:
            out.append(int(part))
    return tuple(out)


class EpisodeStore:
    """Index episodes in .npz shards without copying the raw arrays."""

    def __init__(self, data_dir: str, pattern: str, drop_indices: tuple[int, ...] = ()):
        self.shards = []
        self.episodes = []  # (shard_idx, env_idx, start, end)
        files = sorted(glob.glob(os.path.join(data_dir, pattern)))
        if not files:
            raise FileNotFoundError(f"No shards matching {os.path.join(data_dir, pattern)}")
        for path in files:
            with np.load(path) as z:
                proprio = z["proprio"].astype(np.float32)
                depth = z["depth"]  # uint8
                labels = z["teacher_action"].astype(np.float32)
                command = z["height_command"].astype(np.float32)
                done = z["done"].astype(bool)
            meta_path = path[:-4] + ".json"
            if not os.path.exists(meta_path):
                raise FileNotFoundError(f"Missing metadata for {path}")
            with open(meta_path) as f:
                meta = json.load(f)
            t = int(meta["num_steps"])
            n = int(meta["num_envs"])
            proprio = proprio.reshape(t, n, *proprio.shape[1:])
            # Read before pruning: legacy 64-dim shards include xyz after base_lin_vel.
            height_index = {61: 12, 64: 15}[proprio.shape[-1]]
            base_height = proprio[..., height_index]
            command = command.reshape(t, n)
            low = command < 0.30
            done = done.reshape(t, n)
            # Count the actual switch and all frames where posture still lags the command.
            transition = np.abs(command - base_height) > 0.05
            transition[1:] |= (low[1:] != low[:-1]) & ~done[:-1]
            if drop_indices:
                raw_dim = proprio.shape[-1]
                if any(i < 0 or i >= raw_dim for i in drop_indices):
                    raise ValueError(f"drop indices {drop_indices} out of range for dim {raw_dim}")
                keep = [i for i in range(raw_dim) if i not in set(drop_indices)]
                proprio = proprio[..., keep]
                if not getattr(self, "_drop_logged", False):
                    print(f"[DATA] dropping proprio indices {list(drop_indices)}: "
                          f"{raw_dim} -> {proprio.shape[-1]} dims", flush=True)
                    self._drop_logged = True
            depth = depth.reshape(t, n, *depth.shape[1:])
            labels = labels.reshape(t, n, *labels.shape[1:])
            self.shards.append({
                "proprio": proprio, "depth": depth, "labels": labels,
                "low": low, "transition": transition, "done": done, "path": path,
            })
            si = len(self.shards) - 1
            for env in range(n):
                start = 0
                for step in range(t):
                    if done[step, env]:
                        if step + 1 > start:
                            self.episodes.append((si, env, start, step + 1))
                        start = step + 1
                if start < t:
                    self.episodes.append((si, env, start, t))
        lengths = [e[3] - e[2] for e in self.episodes]
        print(
            f"[DATA] {len(files)} shards, {len(self.episodes)} episodes, "
            f"len min/mean/max = {min(lengths)}/{np.mean(lengths):.1f}/{max(lengths)}",
            flush=True,
        )

    def split(self, val_ratio: float):
        eps = list(self.episodes)
        rng = random.Random(1234)
        rng.shuffle(eps)
        n_val = int(len(eps) * val_ratio)
        return eps[n_val:], eps[:n_val]

    def sample_batch(self, episodes, batch_size, seq_len, burn_in, device):
        valid = [e for e in episodes if (e[3] - e[2]) >= burn_in + seq_len]
        if not valid:
            raise RuntimeError(
                f"No episode long enough for burn_in={burn_in} + seq_len={seq_len}; "
                f"max episode length={max(e[3] - e[2] for e in episodes)}"
            )
        batch = {key: [] for key in ("proprio", "depth", "labels", "low", "transition")}
        for _ in range(batch_size):
            si, env, start, end = random.choice(valid)
            s = random.randint(start + burn_in, end - seq_len)
            for key, values in batch.items():
                lo = s - burn_in if key in ("proprio", "depth") else s
                values.append(self.shards[si][key][lo:s + seq_len, env])

        # Stack time-major for the recurrent network. Labels exclude the burn-in prefix.
        tensors = {
            key: torch.from_numpy(np.stack(values, axis=1)).to(device)
            for key, values in batch.items()
        }
        tensors["depth"] = tensors["depth"].float().div_(255.0)
        return tensors


def height_loss(logits, low, transition, transition_weight):
    bce = F.binary_cross_entropy_with_logits(logits, low.float(), reduction="none")
    weights = torch.where(transition, transition_weight, 1.0)
    return (weights * bce).sum() / weights.sum()


def batch_loss(student, height_head, batch, args):
    # Keep gradients through burn-in, but apply both losses only to the following sequence.
    features, _ = student.sequence_features(batch["proprio"], batch["depth"])
    features = features[args.burn_in:]
    actions = student.actor(features)
    criterion = F.l1_loss if args.loss == "l1" else F.smooth_l1_loss
    action = criterion(actions, batch["labels"])
    logits = height_head(features).squeeze(-1)
    low, transition = batch["low"], batch["transition"]
    height = height_loss(logits, low, transition, args.height_transition_weight)
    correct = (logits.detach() >= 0) == low
    metrics = {
        "action": action.detach(), "height_bce": height.detach(),
        "height_acc": correct.float().mean(),
        "crouch": (correct & transition & low).sum(), "crouch_n": (transition & low).sum(),
        "rise": (correct & transition & ~low).sum(), "rise_n": (transition & ~low).sum(),
    }
    return action + args.height_loss_coef * height, metrics


def format_metrics(metrics):
    parts = [f"{k}={metrics[k].item():.4f}" for k in ("action", "height_bce", "height_acc")]
    for phase in ("crouch", "rise"):
        count = metrics[phase + "_n"].item()
        parts.append(f"{phase}_correct={metrics[phase].item()}/{count}" if count else f"{phase}_correct=n/a")
    return " ".join(parts)


def main():
    args = parse_args()
    if args.height_loss_coef < 0 or args.height_transition_weight < 1:
        raise ValueError("Expected height_loss_coef >= 0 and height_transition_weight >= 1")
    if args.seq_len < 1 or args.burn_in < 0:
        raise ValueError("Expected seq_len >= 1 and burn_in >= 0")
    print(f"[CONFIG] seq_len={args.seq_len} burn_in={args.burn_in} "
          f"height_loss_coef={args.height_loss_coef} transition_weight={args.height_transition_weight}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    drop_indices = parse_drop_indices(args.drop_proprio_indices)
    store = EpisodeStore(args.data_dir, args.pattern, drop_indices)
    train_eps, val_eps = store.split(args.val_ratio)
    if not train_eps:
        raise RuntimeError("No training episodes")
    sh = store.shards[0]
    proprio_dim = sh["proprio"].shape[-1]
    depth_shape = tuple(sh["depth"].shape[2:])
    action_dim = sh["labels"].shape[-1]

    student = VisualGRUStudent(
        proprio_dim=proprio_dim,
        depth_shape=depth_shape,
        action_dim=action_dim,
    ).to(args.device)
    # Keep the deployment state_dict unchanged, including for strict checkpoint loading.
    height_head = torch.nn.Linear(student.rnn_hidden_dim, 1).to(args.device)
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        if "height_head_state_dict" in ckpt:
            height_head.load_state_dict(ckpt["height_head_state_dict"])
            print("[INFO] restored auxiliary height head")
        else:
            print("[INFO] legacy checkpoint, initializing auxiliary height head")
        old_in = state["gru.weight_ih_l0"].shape[1]
        new_in = student.gru.weight_ih_l0.shape[1]
        old_prop = old_in - student.visual_latent_dim
        new_prop = new_in - student.visual_latent_dim
        if old_prop == new_prop:
            student.load_state_dict(state)
            print(f"[INFO] resumed student from {args.resume}", flush=True)
        elif (old_prop == 64 and new_prop == 61 and drop_indices == (3, 4, 5)):
            new_state = student.state_dict()
            keep = [i for i in range(64) if i not in set(drop_indices)]
            for k, v in new_state.items():
                if k == "gru.weight_ih_l0":
                    cols = keep + list(range(64, state[k].shape[1]))
                    new_state[k] = state[k][:, cols].clone()
                elif k in state and state[k].shape == v.shape:
                    new_state[k] = state[k]
                else:
                    print(f"[WARN] resume key not transferred: {k}", flush=True)
            student.load_state_dict(new_state)
            print(f"[INFO] resumed 64-dim student {args.resume} -> 61-dim by pruning base_root_pos", flush=True)
        else:
            raise ValueError(
                f"Cannot resume {old_prop}-dim student into {new_prop}-dim student; "
                f"pass --drop-proprio-indices 3:6 only when converting old 64-dim shards."
            )

    params = [*student.parameters(), *height_head.parameters()]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    val_eps = [ep for ep in val_eps if ep[3] - ep[2] >= args.burn_in + args.seq_len]
    student.train()
    t0 = time.time()
    for it in range(1, args.iterations + 1):
        batch = store.sample_batch(train_eps, args.batch_size, args.seq_len, args.burn_in, args.device)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = batch_loss(student, height_head, batch, args)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        optimizer.step()

        if it == 1 or it % 50 == 0:
            val_s = "n/a"
            if val_eps:
                student.eval()
                with torch.no_grad():
                    val_batch = store.sample_batch(
                        val_eps, min(args.batch_size, len(val_eps)), args.seq_len, args.burn_in, args.device
                    )
                    val, val_metrics = batch_loss(student, height_head, val_batch, args)
                    val_s = f"{val.item():.5f} {format_metrics(val_metrics)}"
                student.train()
            print(f"[TRAIN] iter {it:6d} loss {loss.item():.5f} {format_metrics(metrics)} "
                  f"val {val_s} elapsed {time.time() - t0:.1f}s", flush=True)

        if it % args.save_interval == 0 or it == args.iterations:
            checkpoint = {
                "model_state_dict": student.state_dict(),
                "height_head_state_dict": height_head.state_dict(),
                "iter": it,
                "proprio_dim": proprio_dim,
                "depth_shape": list(depth_shape),
                "action_dim": action_dim,
            }
            ckpt_path = os.path.join(args.save_dir, f"model_{it}.pt")
            torch.save(checkpoint, ckpt_path)
            print(f"[SAVE] {ckpt_path}", flush=True)

    final_path = os.path.join(args.save_dir, "model_final.pt")
    torch.save(checkpoint, final_path)
    print(f"[DONE] {final_path}", flush=True)


if __name__ == "__main__":
    main()
