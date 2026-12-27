# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--log_foot_touchdowns",
    action="store_true",
    help="Log foot touchdown positions relative to the robot base.",
)
parser.add_argument(
    "--touchdown_env",
    type=int,
    default=0,
    help="Environment index used by --log_foot_touchdowns.",
)
parser.add_argument(
    "--record-obs",
    type=str,
    default=None,
    help="Record env-0 policy obs per step to this CSV (deployment obs diffing).",
)
parser.add_argument("--record-steps", type=int, default=500, help="Steps to record (50Hz policy steps).")
parser.add_argument(
    "--record-height",
    type=float,
    default=0.30,
    help="Pin height_command obs to this value while recording (deployment default 0.30).",
)
parser.add_argument(
    "--zero-commands",
    action="store_true",
    help="Pin velocity command (env term + obs) to zero while recording: quiet standing.",
)
parser.add_argument(
    "--act-log",
    type=str,
    default="/tmp/go2_act_play.csv",
    help="Path for the 12-dim policy action log (default on).",
)
parser.add_argument(
    "--no-act-log",
    action="store_true",
    help="Disable the 12-dim policy action log.",
)
parser.add_argument(
    "--fixed-start-step",
    type=int,
    default=0,
    help="前 N 拍 fixed 动作=0（默认蹲姿，原地站稳），之后才切 0.5 —— 复刻 bridge 侧"
    "'先静置再准静态前倾'的时序，用于 0.5 定值 plant 对照（0 = 从第 0 拍就是 0.5，旧行为）",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import time

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import go2_demo.tasks  # noqa: F401
from foot_touchdown_logger import FootTouchdownLogger


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path, load_optimizer=False)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    touchdown_logger = None
    if args_cli.log_foot_touchdowns:
        touchdown_logger = FootTouchdownLogger(env.unwrapped, args_cli.touchdown_env)

    # reset environment
    obs = env.get_observations()
    timestep = 0

    # obs 录制（部署对比用）：每步把喂给策略的 env-0 观测写入 CSV，
    # 可选把速度指令钉 0 / 高度指令钉定值，使与 bridge 版静站可比
    def _as_batch(o):
        # distill play 路径 get_observations 返回 TensorDict（键=观测组名：
        # policy=教师252维 / student=学生65维），录制要用 student 组
        if hasattr(o, "keys"):
            if "student" in o.keys():
                o = o["student"]
            elif "policy" in o.keys():
                o = o["policy"]
        return o.reshape(1, -1) if o.dim() == 1 else o

    rec_fh = None
    if args_cli.record_obs:
        rec_fh = open(args_cli.record_obs, "w")
        _n = _as_batch(obs).shape[1]
        rec_fh.write("t," + ",".join(f"o{i}" for i in range(_n)) + "\n")
        print(f"[INFO] Recording env-0 obs (type={type(obs).__name__}, "
              f"shape={tuple(obs.shape)}, {_n} dims) to {args_cli.record_obs}")
        if args_cli.record_steps * dt < 10.0:
            print(f"[INFO] Recording {args_cli.record_steps} steps = {args_cli.record_steps * dt:.1f}s")

    # 网络输出录制（12 维 action，默认开启）：记录未 clip 的原始策略输出，
    # 与部署侧 /tmp/go2_act_bridge.csv 同格式（t,a0..a11, 50Hz）可直接对比
    act_fh = None
    if not args_cli.no_act_log:
        act_fh = open(args_cli.act_log, "w")
        act_fh.write("t," + ",".join(f"a{i}" for i in range(12)) + "\n")
        print(f"[INFO] Recording 12-dim policy actions to {args_cli.act_log}")

    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)

            # 准静态对照：前 fixed-start-step 拍输出 0（=默认蹲姿目标），之后切 0.5
            _fixed_val = 0.5 if timestep >= args_cli.fixed_start_step else 0.0
            fixed_actions = torch.full(
                (env.unwrapped.num_envs, 12), _fixed_val, device=env.unwrapped.device,
            )
            if act_fh is not None:
                _a = actions.reshape(1, -1)[0].detach().float().cpu().numpy()
                act_fh.write(f"{timestep * dt:.4f}," + ",".join(f"{v:.6f}" for v in _a) + "\n")
                act_fh.flush()
            # env stepping
            obs, _, dones, _ = env.step(actions)
            # obs, _, dones, _ = env.step(fixed_actions)
            # reset recurrent states for episodes that have terminated
            policy_nn.reset(dones)
            if rec_fh is not None:
                _ob = _as_batch(obs)
                if args_cli.zero_commands:
                    # 指令项钉零（先钉环境命令项本体，再钉观测里的指令段）
                    _cm = env.unwrapped.command_manager
                    _cm.get_term("base_velocity").vel_command_b.fill_(0.0)
                    _ob[:, 12:15] = 0.0
                _ob[:, 15] = args_cli.record_height
                _cm = env.unwrapped.command_manager
                _cm.get_term("height_command").command.fill_(args_cli.record_height)
                _row = _ob[0].detach().cpu().numpy()
                rec_fh.write(f"{timestep * dt:.4f}," + ",".join(f"{v:.6f}" for v in _row) + "\n")
        timestep += 1
        if rec_fh is not None and timestep >= args_cli.record_steps:
            print(f"[INFO] obs recording done: {args_cli.record_obs}")
            break
        if touchdown_logger is not None:
            touchdown_logger.update(timestep, dones)
        if args_cli.video:
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    if touchdown_logger is not None:
        touchdown_logger.print_summary()

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
