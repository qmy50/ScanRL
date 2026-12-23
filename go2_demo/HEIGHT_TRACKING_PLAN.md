# Go2 速度 + 高度双指令跟踪 改造方案

> **⚠️ 2026-10-02 状态：本文档已按 9-29 代码快照撰写，部分内容过时；平地默认版已实施完成，以 `NOTES_2026-10-02.md` 第一节的实施记录为准。**
> 与本文的主要差异：默认站高 0.30（非 0.40）；阶段2范围 [0.20, 0.38]（非 [0.25, 0.45]，上限受运动学限制）；
> 终止项参数名 `minimum_height`；注册 entry_point 用 `aer_env:AERManagerBasedRLEnv`；
> 不加重复的 joint_pos_limits（已有 -10 项）；需同步 symmetry.py、aer_env.py 正项集合、蒸馏 rnn_hidden_dim(252)；
> 本版为平地（USE_CURRICULM=False），粗糙地形需先改地形相对高度（见 NOTES 暂缓项）。

> 日期：2026-09-29
> 目标项目：`/workspace/go2_demo`（editable 安装，改完即生效，无需重装）
> 任务：在现有 `Go2-velocity-v0` 速度跟踪环境上，加入**基座高度指令跟踪**模式
> 参考项目：`/workspace/parkour`（Robot Parkour Learning, CoRL 2023）

---

## 0. 已核对的环境事实（改动前先读，避免踩坑）

| 项 | 值 |
|---|---|
| Python 解释器 | `/workspace/isaaclab/_isaac_sim/kit/python/bin/python3`（3.11.13） |
| isaaclab 版本 | 0.54.2，editable → `/workspace/isaaclab/source/isaaclab` |
| go2_demo | editable 安装在同一 site-packages，**只改 `/workspace/go2_demo` 这份** |
| go2.usd 模型 | 已就位（`assets/robot/unitree_model/Go2/usd/go2.usd`） |
| 训练入口 | `/workspace/go2_demo/scripts/rsl_rl/train.py`（支持 `--resume`，见 `cli_args.py`） |
| 终端运行方式 | 不要用 conda base！用 `python.sh`（见第 5 节命令） |

**已验证可用的内置 API**（在 `/workspace/isaaclab/source/isaaclab/isaaclab/envs/mdp/` 下核对过）：

- `mdp.base_pos_z` — 当前基座高度观测（observations.py:44）
- `mdp.generated_commands` — 读取指令项观测（observations.py:675）
- `mdp.root_height_below_minimum` — 低于最小高度终止（terminations.py:63）
- `mdp.joint_pos_limits` — 超软关节限位惩罚（rewards.py:189，≈ parkour 的 `exceed_dof_pos_limits`）
- `CommandTerm` 自定义指令基类（managers/command_manager.py：`_resample_command` / `_update_command` / `_update_metrics` / `command` 属性）
- `ArticulationData.root_pos_w`（articulation_data.py:1016）

---

## 1. 改动清单总览

| # | 文件 | 动作 | 目的 |
|---|---|---|---|
| ~~0~~ | ~~`go2_demo_velocity.py` ObservationsCfg~~ | ~~修复~~ | ~~CriticCfg bug~~ **已核实不存在**（本版本 `concatenate_terms` 默认 True，见第 2 节） |
| 1 | `mdp/commands.py` | 新建 | 自定义 `UniformHeightCommand` 高度指令采样器 |
| 2 | `mdp/__init__.py` | +1 行 | 导出新模块 |
| 3 | `mdp/rewards.py` | 追加 | `track_base_height_exp` 高度跟踪奖励 |
| 4 | `go2_demo_velocity.py` | 修改 | Commands/obs/rewards/terminations 接入高度指令 |
| 5 | `go2_demo_velocity.py` 尾部 + `__init__.py` | 追加 | 阶段 2 的宽范围子类 cfg + 新 gym id |
| 6 | `agents/rsl_rl_ppo_cfg.py` | 修改 | 网络/训练超参仍是 cartpole 模板值，必改（见第 11 节） |

设计原则（借鉴 parkour）：**观测维度一次到位**（第一天就含 `height_cmd(1) + base_pos_z(1)`），两阶段训练只改指令**范围**，不改网络结构 → 阶段 2 可以直接 `--resume` 阶段 1 的 checkpoint。

---

## 2. ~~修复 CriticCfg~~（2026-09-29 更正：此版本不需要）

> **实测更正**：无头冒烟测试中 `obs["critic"].shape = (4, 235)` 拼接正常；源码
> `isaaclab/managers/manager_term_cfg.py:202` 中 **`concatenate_terms: bool = True` 是默认值**。
> 之前担心的 bug 在 isaaclab 0.54.2 上**不存在，无需修改**。
> （可选优化：critic 组加 `__post_init__` 设 `enable_corruption=False`，让 critic 观测不带噪声，不加也能训。）

---

## 3. 新建 `mdp/commands.py`

路径：`source/go2_demo/go2_demo/tasks/manager_based/go2_demo/mdp/commands.py`

```python
import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass


class UniformHeightCommand(CommandTerm):
    """均匀采样的基座高度指令，shape (num_envs, 1)。

    阶段1（纯速度）：把 ranges 设为 (0.40, 0.40) 常数即可；
    阶段2（高度跟踪）：放宽到 (0.25, 0.45)。
    """

    cfg: "UniformHeightCommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._cmd = torch.zeros(self.num_envs, 1, device=self.device)

    def _resample_command(self, env_ids):
        r = self.cfg.ranges
        self._cmd[env_ids, 0] = r.min_h + (r.max_h - r.min_h) * torch.rand(
            len(env_ids), device=self.device
        )

    def _update_command(self):
        pass  # 指令保持常值，直到下次重采样

    def _update_metrics(self):
        z = self._env.scene[self.cfg.asset_name].data.root_pos_w[:, 2]
        self.metrics["error_abs"] = torch.abs(z - self._cmd[:, 0]).mean()

    @property
    def command(self):
        return self._cmd


@configclass
class UniformHeightCommandCfg(CommandTermCfg):
    @configclass
    class Ranges:
        min_h: float = 0.40   # 阶段1：默认站高，范围退化成常数
        max_h: float = 0.40

    ranges: Ranges = Ranges()
    asset_name: str = "robot"
    # resampling_time_range / debug_vis 在 env cfg 里给
```

`mdp/__init__.py` 追加一行：

```python
from .commands import *  # noqa: F401, F403
```

---

## 4. `mdp/rewards.py` 追加高度跟踪奖励

```python
def track_base_height_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """跟踪基座高度指令的 exp 形式奖励（平地上 root z ≈ 离地高度）。"""
    z = env.scene[asset_cfg.name].data.root_pos_w[:, 2]
    h_cmd = env.command_manager.get_term(command_name).command[:, 0]
    return torch.exp(-((z - h_cmd) ** 2) / std**2)
```

---

## 5. `go2_demo_velocity.py` 接入（4 处）

### 5.1 import 部分

把 `import isaaclab.envs.mdp as mdp` 替换为（本地 mdp 已 re-export 全部内置项，写法与 `go2_demo_env_cfg.py` 一致）：

```python
from . import mdp
```

### 5.2 CommandsCfg 注册

```python
@configclass
class CommandsCfg:
    base_velocity = mdp.UniformVelocityCommandCfg(...)  # 原样保留

    # 高度指令（阶段1范围为常数0.40）
    height_command = mdp.UniformHeightCommandCfg(
        resampling_time_range=(10.0, 10.0),
        debug_vis=False,
    )
```

### 5.3 观测：PolicyCfg 和 CriticCfg **都**加两项（现有 8 项不动）

```python
        # 高度指令（目标）
        height_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "height_command"})
        # 当前基座高度（反馈）
        base_height = ObsTerm(func=mdp.base_pos_z)
```

### 5.4 RewardsCfg 加两项

```python
    # 高度跟踪
    track_base_height = RewTerm(
        func=mdp.track_base_height_exp,
        weight=1.5,
        params={"command_name": "height_command", "std": 0.1},
    )
    # 超软关节限位惩罚（蹲低时大腿/小腿贴限位，防异常姿态；借自 parkour）
    exceed_joint_limits = RewTerm(func=mdp.joint_pos_limits, weight=-0.8)
```

### 5.5 TerminationsCfg 加低高度兜底

```python
    # 塌陷保护（parkour 的 z_low）
    base_height_below_min = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum": 0.18})
```

> 可选：上界没有内置函数，需要的话在 `mdp/terminations.py` 仿照写一个 `root_height_above_maximum(maximum)`，阈值 0.55。第一版可以先不加（有 `bad_orientation` 兜底）。

---

## 6. 阶段 2 子类 + 新任务注册

`go2_demo_velocity.py` 文件末尾追加：

```python
@configclass
class GO2RobotDemoHeightWideCfg(GO2RobotDemoEnv):
    """阶段2：放宽高度指令范围 [0.25, 0.45]（观测/网络结构与阶段1完全一致，可 --resume）。"""

    def __post_init__(self):
        super().__post_init__()
        self.commands.height_command.ranges.min_h = 0.25
        self.commands.height_command.ranges.max_h = 0.45
```

`tasks/manager_based/go2_demo/__init__.py` 追加注册：

```python
gym.register(
    id="Go2-velocity-height-wide-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.go2_demo_velocity:GO2RobotDemoHeightWideCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)
```

> 阶段 1 直接用原 `Go2-velocity-v0`（高度范围常数 [0.40, 0.40]，等价纯速度任务，但观测里已含高度项）。

---

## 7. 训练流程（两阶段，借 parkour 热启动链）

```bash
PY=/workspace/isaaclab/_isaac_sim/python.sh
cd /workspace/go2_demo

# ---- 阶段 1：纯速度（高度指令恒 0.40），训到会走（约 2000~3000 iter）
$PY scripts/rsl_rl/train.py --task Go2-velocity-v0 --num_envs 4096

# ---- 阶段 2：加载阶段1权重，放宽高度范围继续训
$PY scripts/rsl_rl/train.py --task Go2-velocity-height-wide-v0 --num_envs 4096 \
    --resume <阶段1的日志目录，如 logs/rsl_rl/go2_velocity_...>

# ---- 播放验证
$PY scripts/rsl_rl/play.py --task Go2-velocity-height-wide-v0 --num_envs 1
```

> 若 4096 env 显存不够，先降到 2048 跑通再说；`--headless` 后台训练加 `--video 0`。
> 阶段切换后注意看 tensorboard：`commands/height_command/error_abs`（我们自定义的 metric）应从 ~0.15 收敛到 <0.03。

---

## 8. 调参速查表

| 现象 | 处理 |
|---|---|
| 机器人蹲着不走 | 降 `track_base_height` 权重（1.5 → 1.0），或升 `track_lin_vel_xy_exp` |
| 走路但完全不理高度 | 升到 2.0~2.5，或减小 `std`（0.1 → 0.05） |
| 蹲到很低时抖动/贴限位 | 加大 `exceed_joint_limits` 惩罚，或收窄下限（0.25 → 0.28） |
| 不敢蹲 | 检查 `undesired_contacts` 里的 `.*_calf` / `.*thigh`，蹲姿小腿易近地误触发，可把 threshold 放宽到 2.0 或去掉这两项 |
| 想练更极限的蹲姿 | 参照 parkour `z_low`/`z_high`，给高度上下界各自单独终止阈值 |

---

## 9. 验证清单（改完当晚冒烟测试）

1. `__import__` 冒烟：`$PY -c "from go2_demo.tasks.manager_based.go2_demo import go2_demo_velocity"`（在任意目录）——无报错说明语法/导入 OK
2. 小规模起环境：`$PY scripts/random_agent.py --task Go2-velocity-height-wide-v0 --num_envs 16`（random_agent/zero_agent 不训策略，只验证 env 能 reset/step）
3. 观测维度检查：打印 `env.observation_space["policy"]`，应为原 235 维 + 高度指令 1 + 基座高度 1（height_scan 维度不变）
4. 再跑 50 iter 训练确认 loss 正常下降、无 critic 形状报错
5. 阶段 1 正式训练前，确认 `CriticCfg` 修复已生效（不报 concatenate/shape 错）

---

## 10. 附录：来自 parkour 的借鉴点归档

| 借鉴点 | 来源 | 落地位置 |
|---|---|---|
| 技能热启动（resume 链） | `go1_crawl_config.py:112-116` | 第 7 节两阶段流程 |
| `z_low` 高度终止 | `legged_robot_field.py:73-89` | 第 5.5 节 |
| 超关节限位惩罚 | crawl config `exceed_dof_pos_limits=-0.8` | 第 5.4 节 `joint_pos_limits` |
| 观测维度恒定设计 | 各技能共享 obs 结构 | 第 1 节设计原则 |
| （以后）教师-学生+蒸馏 | `go1_field_distill_config.py` + `rsl_rl/modules/` | 暂不实施，sim2real 阶段再看 |
| （以后）传感器延迟随机化 | crawl config `latency_range` | 暂不实施 |

---

## 11. `agents/rsl_rl_ppo_cfg.py` 网络与超参（2026-09-29 补充，⚠️ 必改）

**现状**：该文件还是 cartpole 模板默认值（hidden [32,32] / 16 步 / 150 iter），对 235 维观测的四足任务严重欠拟合。教程（Unitree-Go2-Demo 那份）的值 actor [512,256,128] 对，但 **critic 仍是 [32,32]**（不对称，value loss 下不去）、**num_steps_per_env=124 疑似 24 的笔误**。

**推荐**（对照官方 `anymal_d` 平地速度任务）：

```python
@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24       # 官方值；不要用教程的 124
    max_iterations = 3000        # 官方 1500 走稳；留余量到 3000
    save_interval = 100
    experiment_name = "go2_demo"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],   # 与 critic 保持一致
        critic_hidden_dims=[512, 256, 128],  # 不要留 [32, 32]
        activation="elu",
    )
    algorithm = ...  # 其余不动
```

**容量参考**：

| 配置 | actor 参数量 | 说明 |
|---|---|---|
| [32, 32] | ~9.0k | 模板遗留，欠拟合，学不会 |
| [512, 256, 128] | ~287k | 官方/legged_gym 一脉的默认，够用 |

**约束**：`hidden_dims` 在两阶段之间**不能变**（阶段 2 `--resume` 加载阶段 1 checkpoint，网络形状必须一致），所以务必在阶段 1 开训前定稿。每次迭代样本量 = num_envs × num_steps_per_env（4096×24 ≈ 10 万条）。

---

## 12. 已实施的运行修复（2026-09-29 17:35，已完成）

**症状**：GUI 模式启动后窗口一直空白、无机器人，连 "Starting the simulation" 都走不到，约 2 分钟无进展。

**根因**：场景资源从 NVIDIA S3 云端（`omniverse-content-production.s3-us-west-2.amazonaws.com`）下载，本机到 S3 速度很慢；kit 日志可见天空 HDR（首次 21s）、指令箭头 USD 等逐个等待下载。**已在 `go2_demo_velocity.py` 移除全部三处云端引用**：

1. 天空 HDR 贴图 → 改为纯色 `DomeLightCfg(color=(0.9,0.9,0.9), intensity=750.0)`
2. 地面 MDL 材质（`ISAACLAB_NUCLEUS_DIR`）→ 整段删除（顺带消除了黑地面警告）
3. 速度指令 `debug_vis` → 暂关（指令箭头 USD 也从云端拉）

> **17:50 更新**：用户反馈最后一次启动完全成功——天空 HDR 已下完进本地缓存，之前的"卡死"确认为云端下载慢。
> 因此已把 `debug_vis=True` **改回**（期望/当前速度箭头恢复，箭头 USD 走本地缓存不再卡）。
> 天空/地面贴图保持纯色（更快更稳）；想恢复原视觉效果的话：
> - 天空：`texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr"`（已缓存）
> - 地面：把删除的 `visual_material=sim_utils.MdlFileCfg(mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/....mdl", ...)` 加回 terrain

**验证**（无头冒烟 `/tmp/test_env.py`，4 envs）：`policy obs (4,235)`、`critic obs (4,235)`（维度与第 8 节预测一致）、`action (4,12)`、step 正常、reward 合理。✅

**注意**：GUI 首次启动仍需等 RTX 着色器编译（约 1-3 分钟，之后有缓存会快）；训练一律 `--headless`。若以后想要好看的地面/天空/指令箭头，可把这三项改回，等云端资源进本地缓存后就不再卡。
