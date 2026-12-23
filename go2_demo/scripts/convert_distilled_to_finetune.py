# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""把蒸馏 checkpoint (DistillationRunner 格式) 转换成 StudentFinetune (PPO) 可加载的格式.

键名映射: memory_s.* -> memory_a.*, student.* -> actor.*, 丢弃 teacher.*.
critic (memory_c/critic) 蒸馏阶段不存在, 随机初始化, 由 PPO 微调重新学习.

用法:
    python scripts/convert_distilled_to_finetune.py \
        --src /workspace/AER-Adaptive-gait/checkpoints/distilled_student.pt \
        --dst /workspace/AER-Adaptive-gait/checkpoints/distilled_student_finetune.pt
"""

import argparse
from pathlib import Path

import torch
from tensordict import TensorDict

from rsl_rl.modules import ActorCriticRecurrent

# 与 go2_demo StudentFinetuneRunnerCfg / go2_demo_velocity.py 保持一致
NUM_STUDENT_OBS = 57   # StudentCfg: 3+3+3+12+12+12+12
NUM_CRITIC_OBS = 247   # CriticCfg: 3+3+3+3+12+12+12+12+187
NUM_ACTIONS = 12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="蒸馏 checkpoint 路径")
    parser.add_argument("--dst", type=Path, required=True, help="转换后 checkpoint 输出路径")
    args = parser.parse_args()

    # 按 StudentFinetuneRunnerCfg 的结构构建目标网络 (critic 随机初始化)
    obs = TensorDict(
        {"student": torch.zeros(1, NUM_STUDENT_OBS), "critic": torch.zeros(1, NUM_CRITIC_OBS)},
        batch_size=[1],
    )
    policy = ActorCriticRecurrent(
        obs=obs,
        obs_groups={"policy": ["student"], "critic": ["critic"]},
        num_actions=NUM_ACTIONS,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=0.1,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        rnn_type="gru",
        rnn_hidden_dim=247,
        rnn_num_layers=1,
    )

    src = torch.load(args.src, map_location="cpu", weights_only=False)
    renamed = {}
    for key, value in src["model_state_dict"].items():
        if key.startswith("teacher."):
            continue  # 蒸馏用的冻结教师, PPO 微调不需要
        renamed[key.replace("memory_s.", "memory_a.").replace("student.", "actor.")] = value

    # 这个 rsl_rl 版本的 load_state_dict 被重写为返回 bool, 所以手动对比键集合
    target_keys = set(policy.state_dict())
    unexpected = sorted(set(renamed) - target_keys)
    missing = sorted(target_keys - set(renamed))
    assert not unexpected, f"意外的键: {unexpected}"
    assert all(k.startswith(("critic.", "memory_c.")) for k in missing), (
        f"actor/GRU 权重没有全部加载: {missing}"
    )
    policy.load_state_dict(renamed, strict=False)  # 形状不匹配时仍会 raise
    print(f"[INFO] 已加载学生权重 {len(renamed)} 项; critic 随机初始化 {len(missing)} 项")

    # 自检: 和 OnPolicyRunner.load 相同的 strict 路径
    fresh = ActorCriticRecurrent(
        obs=obs,
        obs_groups={"policy": ["student"], "critic": ["critic"]},
        num_actions=NUM_ACTIONS,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=0.1,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        rnn_type="gru",
        rnn_hidden_dim=247,
        rnn_num_layers=1,
    )
    fresh.load_state_dict(policy.state_dict(), strict=True)

    # optimizer 用全新状态 (param 结构与 runner 内一致, 单参数组)
    optimizer_state = torch.optim.Adam(policy.parameters(), lr=5.0e-4).state_dict()
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer_state,
            "iter": 0,
            "infos": src.get("infos", {}),
        },
        args.dst,
    )
    print(f"[INFO] strict 加载自检通过, 已保存: {args.dst}")


if __name__ == "__main__":
    main()
