# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


gym.register(
    id="Template-Go2-Demo-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_env_cfg:Go2DemoEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-Distill-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DistillationRunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-StudentFinetune-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StudentFinetuneRunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-height-wide-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightWideEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 离散两档高度任务：只训练 0.25 m（趴下走）和 0.35 m（正常走），两档各 50% 概率。
# 适合上层只会发这两个固定高度档位的场景。
gym.register(
    id="Go2-velocity-height-two-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightTwoEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 两档高度的蒸馏/微调任务：必须与教师使用同一个离散高度环境，
# 保证 0.25/0.35 的指令分布一致；学生观测 65 维（含 height_command + base_height）。
gym.register(
    id="Go2-velocity-height-two-Distill-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightTwoEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DistillationRunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-height-two-StudentFinetune-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightTwoEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StudentFinetuneRunnerCfg",
    },
)

# 两档高度 + 固定悬空平板（第一步验证场景）：
# 平板下沿净空 0.32 m，x 范围 0.9~2.1 m，3.2 m 宽赛道两侧有墙。
# 平板/侧墙是独立静态碰撞 prim，不进入 /World/ground，不污染 height_scanner。
gym.register(
    id="Go2-velocity-height-two-crawl-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightTwoCrawlEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-height-two-crawl-Distill-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightTwoCrawlEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DistillationRunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-height-two-crawl-StudentFinetune-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightTwoCrawlEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StudentFinetuneRunnerCfg",
    },
)

# 特权教师任务：教师 policy 252 维 = 65 本体 + 187 头顶净空图（替代原地面 height_scan）。
# 先平地阶段训练两档高度教师，再从该 checkpoint 热启动钻洞阶段。
gym.register(
    id="Go2-velocity-height-two-privileged-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightTwoPrivilegedEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-height-two-crawl-privileged-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightTwoCrawlPrivilegedEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 端到端教师阶段 1：平地固定 0.32 m，无 height_command，无平板。
# 观测 251 = 64 本体 + 187 头顶净空（全 clear）；后续钻洞阶段沿用同一维度续训。
gym.register(
    id="Go2-velocity-flat032-privileged-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoFlat032PrivilegedEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 端到端教师阶段 2：固定悬空平板钻洞，无 height_command。
# 观测 251 与阶段 1 完全一致；reward 中目标高度 0.25（平板区）/0.32（通过后）。
gym.register(
    id="Go2-velocity-crawl032-end2end-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoCrawl032EndToEndEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 轻量版钻洞教师：航向保持 + 净空课程 0.36 -> 0.34 -> 0.32，观测仍为 251 维。
gym.register(
    id="Go2-velocity-crawl032-lightweight-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoCrawlLightweightEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# Parkour Go1 风格教师：76 维观测（本体 + base_pose + obstacle_info + sidewall_distance）
# 世界系速度跟踪 + yaw_abs/lin_pos_y，平地从零训练后热启动钻洞。
gym.register(
    id="Go2-velocity-parkour-flat-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoParkourFlatEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# AER 奖励混合实验：平地、不钻洞、76 维观测，energy/ang 权重对齐 AER。
gym.register(
    id="Go2-velocity-parkour-flat-aer-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoParkourFlatAEREnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# AER 原版 height_s2 步态 + 当前特权观测（base_pose/obstacle）：262 维平地教师。
gym.register(
    id="Go2-velocity-aer-parkour-flat-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoAERParkourFlatEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-parkour-crawl-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoParkourCrawlEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# AER 原版 252 维教师 + supervisor height_command 的 crawl 验证环境。
gym.register(
    id="Go2-velocity-aer-crawl-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoAERCrawlEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 无围墙 + 前置深度相机版 AER crawl 环境。
gym.register(
    id="Go2-velocity-aer-crawl-nowall-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoAERCrawlNoWallEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# DAgger 采集环境：teacher 252 / student 64 / depth 48x64。
gym.register(
    id="Go2-velocity-aer-crawl-dagger-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoAERDistillEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 随机航向版 DAgger 环境：heading target 约 ±14°，板子固定。
gym.register(
    id="Go2-velocity-aer-crawl-dagger-randheading-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoAERDistillRandomHeadingEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 随机航向 + 随机出生距离（x ∈ [-6, -0.5]），用于打破固定位移下蹲捷径。
gym.register(
    id="Go2-velocity-aer-crawl-dagger-randspawn-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoAERDistillRandomSpawnEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# randspawn + 61 维学生（无 base_root_pos）+ 速度指令 0.0~1.0。
gym.register(
    id="Go2-velocity-aer-crawl-dagger-randspawn-v2-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoAERDistillRandomSpawnV2Env",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

# 两档高度 + 原地转向：速度指令混合约 30% 原地转向，高度仍为 0.25/0.35 两档。
# 教师可从 height_two_teacher 热启动；蒸馏/微调必须挂同一个 turn 环境。
gym.register(
    id="Go2-velocity-height-two-turn-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightTwoTurnEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-height-two-turn-Distill-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightTwoTurnEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DistillationRunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-height-two-turn-StudentFinetune-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightTwoTurnEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StudentFinetuneRunnerCfg",
    },
)

# 蒸馏/微调用 height-wide 环境：教师 checkpoint（*_height_s2）在该环境上训练，
# 学生须在相同的指令分布（高度 0.20-0.38）下蒸馏，否则学不到高度跟踪。
# 学生观测 65 维（含 height_command + base_height），由 StudentCfg 全局生效。
gym.register(
    id="Go2-velocity-height-wide-Distill-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightWideEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DistillationRunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-height-wide-StudentFinetune-v0",
    entry_point=f"{__name__}.aer_env:AERManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightWideEnv",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:StudentFinetuneRunnerCfg",
    },
)

gym.register(
    id="Go2-velocity-visual-ppo-scan-v0",
    entry_point=f"{__name__}.scan_env:ScanEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.scan_env:ScanEnvCfg"},
)
