# Go2 深度相机钻障与视觉 PPO 微调（GitHub 上传包）

本目录是从 `/workspace/go2_demo` 整理出的可上传 GitHub 的核心代码与权重，覆盖：

```text
部署视觉学生（go2_lab_env_visual.py）
+ Go2 机器人 USD 资产
+ 教师策略权重（252 维 AER teacher）
+ DAgger 数据采集 / 离线学生训练流程
+ 视觉 PPO 微调流程
+ 当前部署权重 actor_latest.pt
```

目录按原工作区相对路径组织，方便脚本默认路径直接生效。**如果脚本中仍包含绝对路径，请将本目录放到 `/workspace/go2_demo`，或修改脚本顶部路径常量。**

---

## 1. 权重血缘

```text
AER height_two_turn 教师检查点（252 维 teacher MLP）
  logs/rsl_rl/go2_demo/2026-12-25_10-43-24_height_two_turn_distill/model_4999.pt
        │
        │ DAgger 数据采集：teacher 输出 action label；
        │ student 输入 = 61 维 proprio（无 base_root_pos） + 48×64 depth
        │ 任务：Go2-velocity-aer-crawl-dagger-randspawn-v2-v0
        │ （随机出生、随机航向、板厚随机 0.04~0.15m、底面固定 0.34m）
        ▼
DAgger student（PPO 起点）
  dagger_runs/randspawn61_20261227_110106/ckpt_round8_beta0.0/model_final.pt
        │
        │ 视觉 PPO 微调（VisualPPO / SCAN 课程）
        │ train_visual_ppo.py + scan_env.py
        │ V1：warmup 后用 run_visual_ppo_v2.sh 切到 V2 继续
        │ V2 的 L2 -> L3 由 run_visual_ppo_v2_l3.sh 接管
        ▼
当前部署 actor
  logs/visual_ppo_v2/20261227_161051_994175/actor_latest.pt
```

### 权重文件

| 文件 | 大小 | 用途 |
|---|---:|---|
| `logs/rsl_rl/go2_demo/2026-12-25_10-43-24_height_two_turn_distill/model_4999.pt` | 7.3 MB | DAgger teacher 原始检查点（`teacher.*` 为 252→12 MLP） |
| `logs/rsl_rl/go2_demo/2026-12-25_10-43-24_height_two_turn_distill/model_4999_teacher_for_play.pt` | 1.2 MB | 转换后的 teacher，用于 `play.py` 单独查看教师 |
| `dagger_runs/randspawn61_20261227_110106/ckpt_round8_beta0.0/model_final.pt` | 3.8 MB | DAgger 学生 / `train_visual_ppo.py` 默认 PPO 起点 |
| `logs/visual_ppo/20261227_124256_542801/model_1000.pt` | 15 MB | V1 PPO 完整状态（`run_visual_ppo_v2.sh` 默认 resume 点） |
| `logs/visual_ppo_v2/20261227_150301_026488/model_1800.pt` | 15 MB | V2 L2 完整状态（`run_visual_ppo_v2_l3.sh` 默认 resume 点） |
| `logs/visual_ppo_v2/20261227_161051_994175/actor_latest.pt` | 3.8 MB | 当前部署用 actor-only 权重 |

> 权重和 USD 是二进制资产。当前每个文件都小于 GitHub 单文件 100 MB 限制，可直接提交；如后续仓库继续增大，建议使用 Git LFS。`SHA256SUMS.txt` 保存了关键文件的校验值。

---

## 2. 部署：视觉学生 `go2_lab_env_visual.py`

部署入口：

```text
deploy/go2_lab_env_visual.py
deploy/run_lab_env_visual.sh
```

机器人 USD（部署脚本中 `ROBOT_USD` 指向此处）：

```text
source/go2_demo/go2_demo/assets/robot/unitree_model/Go2/usd/go2_test.usd
同目录引用的 USD 片段：
  go2_description_base.usd
  go2_description_physics.usd
  go2_description_sensor.usd
  go2.usd
```

USD 资产依赖：

- 部署只需要 Go2 机器人 USD 文件及同目录引用片段
- 部署脚本内置纯视觉地面 `VisualCube`；不再引用缺失的 `FlatGrid.usd`
- Go2 USD 中仍可能打印 `Nova_Carter.usd` 缺失警告，这是原机器人 USD 的历史引用，不影响当前 Go2 物理、深度相机和策略推理

### 部署能力

- 相机：64×48，`distance_to_image_plane`，hFOV≈85.17°，vFOV≈90°，深度范围 0.03~2.5 m，安装在 base 系 `(0.45, 0, 0.04)`，约下俯 20°
- 学生观测：61 维 proprio + 1×48×64 depth
- 学生网络：`VisualGRUStudent`（CNN + GRU + actor MLP），actor-only
- 控制：50 Hz 策略拍，200 Hz DMCotor 力矩
- 障碍物模式默认与 `go2_lab_env.py` 相同的随机桌板 + 方柱：
  - 桌板厚度 `0.15 m`
  - 桌板底面离地 `0.34 m`（顶面 `0.49 m`）
  - 随机区域 x∈[-5,7], y∈[-3.5,3.5], seed=127
  - `--train-scene` 可切回固定双平板测试场景

### 运行示例

```bash
cd /workspace/go2_demo

# GUI，使用当前部署权重（默认路径）
./deploy/run_lab_env_visual.sh --gui --cmd-source fixed --cmd-vx 0.6 --cmd-wz 0
```

ROS 控制模式：

```bash
./deploy/run_lab_env_visual.sh --gui --cmd-source ros
```

注意：部署脚本会通过 bridge 内部 rclpy 通信；不要在运行 Isaac Sim 的 shell 里 `source /opt/ros/jazzy/setup.bash`（系统 ROS 是 Python 3.12，而 Isaac Sim 是 Python 3.11）。启动脚本已经处理了常见环境变量，详细说明见原工作区笔记。

### 路径注意

`deploy/go2_lab_env_visual.py` 里有两处原工作区绝对路径：

```text
ROBOT_USD = /workspace/go2_demo/source/go2_demo/go2_demo/assets/...
_load_visual_student_class(): /workspace/go2_demo/source/go2_demo/go2_demo/tasks/...
默认 policy: /workspace/go2_demo/logs/visual_ppo_v2/.../actor_latest.pt
```

如果仓库放到其他目录，请改这三处，或用 `--policy` 指定权重；也可以简单地把整个上传包放到 `/workspace/go2_demo`。

---

## 3. 教师策略

### 教师模型

`logs/rsl_rl/go2_demo/2026-12-25_10-43-24_height_two_turn_distill/model_4999.pt`

它来自 `height_two_turn_distill` 实验，检查点结构是 `StudentTeacherRecurrent`：

- student：65 维 proprio + 递归 student 网络
- teacher：252 维 MLP，输入包含 `height_command`、187 维 overhead clearance 等特权信息
- DAgger 的 `collect_dagger.py` 从 checkpoint 中剥离 `teacher.*` 权重，作为 252→12 的冻结 teacher MLP

教师相关训练代码 / 配置在：

```text
source/go2_demo/go2_demo/tasks/manager_based/go2_demo/go2_demo_velocity.py
source/go2_demo/go2_demo/tasks/manager_based/go2_demo/agents/rsl_rl_ppo_cfg.py
scripts/rsl_rl/train.py
NOTES_2026-12-23.md
```

`NOTES_2026-12-23.md` 记录了教师的训练/蒸馏命令以及各任务名，教师任务配置本身包含在 `go2_demo_velocity.py` 和 `__init__.py` 中。

---

## 4. DAgger 流程

### 任务与环境

```text
任务：Go2-velocity-aer-crawl-dagger-randspawn-v2-v0
环境类：GO2RobotDemoAERDistillRandomSpawnV2Env
```

关键配置：

```text
随机出生：x ∈ [-6.0, -0.5], y ∈ [-0.2, 0.2], yaw = 0
随机航向：heading ∈ [-0.25, 0.25] rad
速度指令：lin_vel_x ∈ [0.0, 1.0]；ang_vel_z ∈ [-0.5, 0.5]
episode：30 s（1500 步 @ 50 Hz）
环境间距：x=60 m，y=10 m（mdp/env_spacing.py）
随机板厚：0.04~0.15 m，底面固定 0.34 m（mdp/crawl_events.py）
深度相机：64×48，0.03~2.5 m，10 Hz
student：61 维 proprio + 1×48×64 depth
teacher：252 维 policy
```

### 关键代码

```text
scripts/rsl_rl/collect_dagger.py          # 采集 teacher label + student 动作，beta 混合
scripts/rsl_rl/train_dagger_student.py    # 离线 BC/DAgger，L1 loss，GRU burn-in
scripts/rsl_rl/play_visual_student.py     # 在训练环境 GUI/headless 播放 student
run_randspawn_61_dagger.sh                # 6 轮 beta 1.0→0.8→0.6→0.4→0.2→0.0 一键流程
```

配套环境代码：

```text
source/go2_demo/go2_demo/tasks/manager_based/go2_demo/aer_env.py
source/go2_demo/go2_demo/tasks/manager_based/go2_demo/go2_demo_velocity.py
source/go2_demo/go2_demo/tasks/manager_based/go2_demo/agents/visual_student.py
source/go2_demo/go2_demo/tasks/manager_based/go2_demo/mdp/
  commands.py, observations.py, rewards.py, curriculums.py,
  crawl_events.py, env_spacing.py, scan_course.py, scan_v2.py
```

`run_randspawn_61_dagger.sh` 使用：

```bash
cd /workspace/go2_demo
./run_randspawn_61_dagger.sh
```

默认在 `dagger_runs/randspawn61_<timestamp>/` 保存每轮 shard、日志、checkpoint 和 `run_info.txt`。DAgger shard 数据本身体积较大（每 shard 约 60 MB，多轮累计数百 MB），**未包含在上传包中**，请按脚本重新采集。

训练/播放示意：

```bash
# 训练环境 GUI 播放 DAgger student
PY=/workspace/isaaclab/_isaac_sim/python.sh
$PY scripts/rsl_rl/play_visual_student.py \
  --task Go2-velocity-aer-crawl-dagger-randspawn-v2-v0 \
  --checkpoint /workspace/go2_demo/dagger_runs/randspawn61_20261227_110106/ckpt_round8_beta0.0/model_final.pt \
  --num_envs 1
```

---

## 5. 视觉 PPO 微调流程

### 任务与入口

```text
任务：Go2-velocity-visual-ppo-scan-v0
环境：source/go2_demo/go2_demo/tasks/manager_based/go2_demo/scan_env.py
网络：agents/visual_ppo.py（VisualPPO，跨 rollout 保留 GRU hidden）
课程/场景：mdp/scan_course.py, mdp/scan_v2.py
文档：VISUAL_PPO.md（完整说明课程等级、指标、训练命令）
```

### 训练脚本

```text
scripts/rsl_rl/train_visual_ppo.py       # PPO 主入口
scripts/rsl_rl/check_visual_ppo.py       # 回归检查
run_visual_ppo_finetune.sh               # V1 起点（默认从 DAgger r8 学生开始）
run_visual_ppo_v2.sh                     # V2：从 V1 model_1000 resume
run_visual_ppo_v2_l3.sh                  # V2 L2 model_1800 -> L3
```

### 运行示例

从 DAgger 学生开始 PPO：

```bash
cd /workspace/go2_demo
./run_visual_ppo_finetune.sh
```

V1 后切 V2 / L3：

```bash
./run_visual_ppo_v2.sh
./run_visual_ppo_v2_l3.sh
```

当前部署 actor 来自：

```text
logs/visual_ppo_v2/20261227_161051_994175/actor_latest.pt
```

对应的完整 V2 训练状态文件（`model_1900.pt`~`model_3000.pt`）和 TensorBoard / metrics 日志体积较大，未全部放入上传包；`logs/visual_ppo_v2/20261227_161051_994175/args_1800.json` 保留了 V2 L3 续训参数，`VISUAL_PPO.md` 给出了完整恢复命令。

---

## 6. 目录结构

```text
github_upload/
├── README.md
├── SHA256SUMS.txt
├── VISUAL_PPO.md
├── NOTES_2026-12-23.md
├── pyproject.toml
├── run_randspawn_61_dagger.sh
├── run_visual_ppo_finetune.sh
├── run_visual_ppo_v2.sh
├── run_visual_ppo_v2_l3.sh
├── deploy/
│   ├── go2_lab_env_visual.py
│   └── run_lab_env_visual.sh
├── scripts/rsl_rl/
│   ├── collect_dagger.py
│   ├── train_dagger_student.py
│   ├── play_visual_student.py
│   ├── train_visual_ppo.py
│   ├── check_visual_ppo.py
│   ├── train.py / play.py / ...
├── source/go2_demo/
│   └── go2_demo/
│       ├── assets/robot/...（含 Go2 USD）
│       ├── tasks/manager_based/go2_demo/
│       │   ├── aer_env.py
│       │   ├── scan_env.py
│       │   ├── go2_demo_velocity.py
│       │   ├── agents/
│       │   │   ├── visual_student.py
│       │   │   ├── visual_ppo.py
│       │   │   └── rsl_rl_ppo_cfg.py
│       │   └── mdp/
│       └── ...
├── dagger_runs/randspawn61_20261227_110106/ckpt_round8_beta0.0/model_final.pt
└── logs/
    ├── rsl_rl/go2_demo/2026-12-25_10-43-24_height_two_turn_distill/
    ├── visual_ppo/20261227_124256_542801/model_1000.pt
    └── visual_ppo_v2/
        ├── 20261227_150301_026488/model_1800.pt
        └── 20261227_161051_994175/actor_latest.pt
```

---

## 7. 未包含内容

以下内容体积大或属于实验中间产物，未放入上传包：

- `dagger_data/`、`dagger_data_randsample/`、`dagger_runs/*/data/` 等 DAgger shard（可按 `run_randspawn_61_dagger.sh` 重新生成）
- 各轮 DAgger checkpoint（保留 PPO 起点 `dagger_runs/randspawn61_20261227_110106/ckpt_round8_beta0.0/model_final.pt`）
- V1/V2 的全部 `model_*.pt`、TensorBoard events、metrics/eval 日志（保留必要 resume 点和 `VISUAL_PPO.md`）
- `depth_vis/` 视频、可视化中间文件
- 旧版 `deploy/go2_lab_env.py` 等参考实现
- 旧教师/旧任务的历史实验日志

---

## 8. 环境依赖与快速检查

```text
Isaac Lab 0.54.2
Isaac Sim 5.1
Python 3.11（/workspace/isaaclab/_isaac_sim/python.sh）
PyTorch
rsl_rl（Isaac Lab 自带）
ROS 2 Jazzy bridge（仅 --cmd-source ros 时需要）
```

快速确认文件完整性：

```bash
cd /workspace/go2_demo/github_upload
sha256sum -c SHA256SUMS.txt
```

注意：部署脚本里的路径默认指向 `/workspace/go2_demo/...`；放到 GitHub 后如 clone 到其他目录，请同步修改部署脚本中的 `ROBOT_USD`、视觉学生类路径和默认 policy 路径，或统一使用 `/workspace/go2_demo` 作为运行根目录。
