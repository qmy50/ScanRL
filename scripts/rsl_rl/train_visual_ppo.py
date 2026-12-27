"""Go2 SCAN visual PPO training and deterministic evaluation (no ROS required)."""
import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import time

import torch
from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "dagger_runs/randspawn61_20261227_110106/ckpt_round8_beta0.0/model_final.pt"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--v2", action="store_true", help="Resume with V2 crawl rewards and optimizer settings")
parser.add_argument("--eval_interval", type=int, default=0, help="Periodic evaluation interval, 0 disables")
parser.add_argument("--eval_length", type=int, default=2000, help="Steps per periodic evaluation")
parser.add_argument("--resume", type=Path, help="Full training state, not actor-only export")
parser.add_argument("--run_dir", type=Path)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=128)
parser.add_argument("--iterations", type=int, default=3000, help="Total including resumed iterations")
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--batches", type=int, default=8)
parser.add_argument("--warmup", type=int, default=100)
parser.add_argument("--std", type=float, default=.08)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--save_interval", type=int, default=100)
levels = parser.add_mutually_exclusive_group()
levels.add_argument("--level", type=int, choices=range(5), help="Force a fixed level for testing")
levels.add_argument("--start_level", type=int, choices=range(5),
                    help="Override the starting curriculum level only, keeping automatic progression")
parser.add_argument("--l1_failure_limit", type=float, default=.05,
                    help="Maximum total failure rate for L1 -> L2 only (default 0.05)")
parser.add_argument("--schedule_only", action="store_true", help="Advance without performance gates")
parser.add_argument("--eval_steps", type=int, default=0, help="Deterministic evaluation only")
parser.add_argument("--gui", action="store_true")
args = parser.parse_args()
if not 0 <= args.l1_failure_limit <= 1:
    parser.error("--l1_failure_limit must be a fraction between 0 and 1")
if args.resume and args.checkpoint:
    parser.error("Choose --resume or --checkpoint")
if args.v2 and not args.resume and not args.checkpoint:
    args.resume = ROOT / "logs/visual_ppo/20261227_124256_542801/model_1000.pt"
if not args.resume and not args.checkpoint:
    args.checkpoint = DEFAULT
if args.eval_interval < 0 or args.eval_length < 1:
    parser.error("Invalid periodic evaluation schedule")
if min(args.num_envs, args.steps, args.epochs, args.batches, args.iterations, args.save_interval, args.std) <= 0:
    parser.error("Counts and std must be positive")
if args.warmup < 0 or args.eval_steps < 0 or not (args.resume or args.checkpoint).is_file():
    parser.error("Check checkpoint path and step counts")
app = AppLauncher(headless=not args.gui, enable_cameras=True).app

import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter
import isaaclab_tasks
from isaaclab_tasks.utils import parse_env_cfg
import go2_demo.tasks
from go2_demo.tasks.manager_based.go2_demo.agents.visual_ppo import VisualPPO
from go2_demo.tasks.manager_based.go2_demo.mdp.scan_course import LEVEL_START, OPEN

TASK = "Go2-velocity-visual-ppo-scan-v0"


def snapshot(command):
    keys = list(command.stats)
    result = dict(zip(keys, torch.stack(list(command.stats.values())).tolist())) if keys else {}
    command.stats.clear()
    return result


def summarize(history):
    sums = {}
    for row in history:
        for key, (value, count) in row.items():
            pair = sums.setdefault(key, [0., 0.])
            pair[0] += value
            pair[1] += count
    return {k: v/n for k, (v, n) in sums.items() if n}, {k: int(n) for k, (_, n) in sums.items()}


def eligible(level, ratios, counts, l1_failure_limit=.05):
    # Metrics on the last 100 on-policy rollouts of this level, with explicit denominators.
    if level == 0:
        return True
    i = level - 1
    upper = {"basic_yaw": (.15,.12,.10), "basic_drift": (.10,.08,.06),
             "scan_vel": (.18,.15,.12), "failure": (l1_failure_limit,.03,.02)}
    lower = {"pass": (.90,.92,.95), "rise": (.85,.90,.90), "path": (.80,.85,.90)}
    if any(counts.get(k, 0) < (500 if "_" in k else 20) for k in (*upper, *lower)):
        return False
    return all(ratios[k] <= v[i] for k,v in upper.items()) and all(
        ratios[k] >= v[i] for k,v in lower.items())


@torch.no_grad()
def evaluate(env, agent, steps):
    # Separate episodes and GRU states. Use the same scenario seed at each evaluation.
    command = env.command_manager.get_term("base_velocity")
    agent.actor.reset()
    agent.actor.eval()
    obs, _ = env.reset(seed=args.seed + 10000)
    command.stats.clear()
    for _ in range(steps):
        action = agent.actor.act_inference(obs["student"], obs["depth"])
        obs, _, term, timeout, _ = env.step(action)
        agent.actor.reset(term | timeout)
    metrics, counts = summarize([snapshot(command)])
    agent.actor.train()
    agent.actor.reset()
    return {"level": command.next_level, "metrics": metrics, "counts": counts}


def run(env):
    source = args.resume or args.checkpoint
    state = torch.load(source, map_location="cpu", weights_only=True)
    if args.resume and state.get("version") == 2 and not args.v2:
        raise ValueError("Resume this checkpoint using run_visual_ppo_v2.sh")
    migrating = args.v2 and args.resume and state.get("version", 1) == 1
    start = state["iteration"] if args.resume else 0
    level = state["level"] if args.resume else 0
    if args.level is not None:
        level = args.level
    elif args.start_level is not None:
        print(f"[COURSE] starting at L{args.start_level} (was L{level}), automatic progression enabled",
              flush=True)
        level = args.start_level
    elif args.eval_steps and not args.resume:
        level = 4
    elif args.warmup == 0 and not args.resume:
        level = 1
    command = env.command_manager.get_term("base_velocity")
    command.next_level = level
    obs, _ = env.reset()
    env.terminal_critic = torch.zeros_like(obs["critic"])
    agent = VisualPPO(obs["critic"].shape[-1], env.device, args, state)
    print(f"[SCAN] source={source} level={level} actor=61+depth critic={obs['critic'].shape[-1]} L1_failure_limit={args.l1_failure_limit:.2%}", flush=True)
    if args.eval_steps:
        print("[EVAL]", json.dumps(evaluate(env, agent, args.eval_steps)), flush=True)
        return
    if start >= args.iterations:
        raise ValueError("--iterations must exceed the checkpoint iteration")
    folder = "visual_ppo_v2" if args.v2 else "visual_ppo"
    dest = args.run_dir or ROOT / "logs" / folder / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if args.v2 and dest.resolve() == source.resolve().parent:
        raise ValueError("Choose a new V2 run directory to preserve the source")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"args_{start}.json").write_text(json.dumps(vars(args), indent=2, default=str))
    print(f"[SCAN] run={dest} warmup={args.warmup} steps={args.steps} envs={args.num_envs}", flush=True)
    history = deque(state.get("history", []) if args.resume and not migrating and level == state["level"] else [], maxlen=100)
    with SummaryWriter(str(dest)) as writer, (dest / "metrics.jsonl").open("a") as log:
        for it in range(start+1, args.iterations+1):
            tick = time.monotonic()
            obs, buf, initial = agent.collect(env, obs, args.steps)
            losses = agent.update(buf, initial, it <= args.warmup)
            history.append(snapshot(command))
            metrics, counts = summarize(history)
            info = {"iteration": it, "level": level, "scan_fraction": (command.kind >= OPEN).float().mean().item(),
                    "step_reward": buf["raw_reward"].mean().item(), **losses}
            for k, v in {**info, **metrics}.items():
                writer.add_scalar("PPO/"+k if k in info else "Task/"+k, v, it)
            print(json.dumps({**info, "metrics":metrics, "counts":counts}), file=log, flush=True)
            print(f"[PPO] {it}/{args.iterations} L{level} scan={info['scan_fraction']:.2f} "
                  f"vf={losses['value']:.4f} updates={losses['actor_steps']} kl={losses['kl']:.5f} "
                  f"failure={metrics.get('failure','-')} pass={metrics.get('pass','-')} rise={metrics.get('rise','-')} "
                  f"sec={time.monotonic()-tick:.2f}", flush=True)
            if args.eval_interval and it % args.eval_interval == 0:
                print(f"[EVAL] starting {args.eval_length} steps at iteration {it}", flush=True)
                result = evaluate(env, agent, args.eval_length)
                for name, value in result["metrics"].items():
                    writer.add_scalar("Eval/"+name, value, it)
                with (dest / "eval.jsonl").open("a") as eval_log:
                    print(json.dumps({"iteration": it, **result}), file=eval_log)
                print("[EVAL]", json.dumps(result), flush=True)
                obs, _ = env.reset(seed=args.seed + it)
                command.stats.clear()
            if args.level is None and level < 4:
                earliest = args.warmup if level == 0 else LEVEL_START[level+1]
                if it >= earliest and (args.schedule_only or eligible(level, metrics, counts, args.l1_failure_limit)):
                    level += 1
                    command.next_level = level
                    history.clear()
                    print(f"[COURSE] L{level} on next reset", flush=True)
                elif it >= earliest and it % 50 == 0:
                    print("[COURSE] waiting for L{} metrics: {}".format(level, json.dumps(metrics)), flush=True)
            if it % args.save_interval == 0 or it == args.iterations:
                path = dest / f"model_{it}.pt"
                torch.save(dict(**agent.checkpoint(), version=2 if args.v2 else 1, iteration=it,
                                level=level, history=list(history)), path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
                torch.save({"model_state_dict": agent.actor.state_dict(), "iter": it}, dest / "actor_latest.tmp")
                (dest / "actor_latest.tmp").replace(dest / "actor_latest.pt")
                print(f"[SAVE] {path} and actor_latest.pt", flush=True)


def main():
    torch.manual_seed(args.seed)
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.num_envs)
    if args.v2:
        cfg.enable_v2()
    cfg.seed = args.seed
    env = gym.make(TASK, cfg=cfg).unwrapped
    try:
        run(env)
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
