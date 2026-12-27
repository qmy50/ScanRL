# Go2 视觉 PPO 微调

在 /workspace/go2_demo 运行。训练使用本机 Isaac Lab 的 Python 和 GPU，无需 ROS。默认加载 dagger_runs/randspawn61_20261227_110106/ckpt_round8_beta0.0/model_final.pt，严格匹配 61 维本体观测、48×64 深度和 256 维 GRU。训练不加载教师或高度辅助头。新任务名为 Go2-velocity-visual-ppo-scan-v0，使用专用循环 PPO 入口。

## 开始

```bash
cd /workspace/go2_demo
./run_visual_ppo_finetune.sh
```

每次运行默认新建 logs/visual_ppo/时间戳 目录。可用 --run_dir 指定新目录。默认 128 个环境，每次采集 128 步，共 3000 次迭代。显存紧张时可用 --num_envs 64。默认无界面，--gui 可开启界面。

```bash
# 单独短测，第一轮仅更新 Critic，后两轮允许 Actor 更新
./run_visual_ppo_finetune.sh --num_envs 32 --iterations 3 --warmup 1 --level 1

# 观察训练曲线
/workspace/isaaclab/_isaac_sim/python.sh -m tensorboard.main --logdir logs/visual_ppo
```

每 100 轮和最后一轮保存完整 model_迭代数.pt 和最新部署文件 actor_latest.pt。将 RUN 换成实际目录。

```bash
RUN=/workspace/go2_demo/logs/visual_ppo/实际目录
./run_visual_ppo_finetune.sh --resume "$RUN/model_500.pt" --iterations 3000
./run_visual_ppo_finetune.sh --checkpoint "$RUN/actor_latest.pt" --level 2 --eval_steps 4000 --num_envs 64
./deploy/run_lab_env_visual.sh --gui --policy "$RUN/actor_latest.pt" --yaw-mode rate --cmd-vx 0 --cmd-wz 0.6
```

--resume 恢复网络、优化器、迭代数、课程等级和指标窗口，重新创建仿真和 GRU 隐状态。--iterations 表示目标总轮数。--checkpoint 只初始化 Actor。评估不加动作采样噪声，仍保留场景及本体观测随机化。部署固定模式默认保持零航向，--yaw-mode rate 直接执行角速度。--cmd-source ros 始终读取 /cmd_vel。

## 课程和指标

|等级|最早切换时点|Basic / SCAN 重置采样比例|场景|
|---|---|---|---|
|0|启动|100 / 0|平地、单板、双板，前 100 轮只更新 Critic|
|1|100|70 / 30|原地转向、启停、小角度单板|
|2|500|50 / 50|大角度初始航向、斜向进入单板或双板|
|3|1200|30 / 70|连续平板与折线，最多 4 块|
|4|2200|20 / 80|最多 5 块，部分路径暂停后从当前位置重新跟踪|

比例是重置时的概率。任务持续时间不同，实时 scan_fraction 可能偏离。每次升级只影响下一次重置。等级 1 至 3 在最早切换时点后还要通过最近 100 次 rollout 的指标门槛，未满足可能一直停在当前级。阈值见 scripts/rsl_rl/train_visual_ppo.py 的 eligible。使用 --schedule_only 可仅按迭代数推进，--level 0 至 4 固定等级。--level 不关闭预热，若要直接更新 Actor 另加 --warmup 0。

metrics.jsonl 保存窗口平均值与样本计数，TensorBoard 记录 PPO 和 Task 两组曲线。basic_yaw、scan_yaw 是转向时的角速度绝对误差，drift 是转向时平移速度，vel 是非转向时的平移误差范数。pass 从板内前半段进入且基座越过后沿 0.35 m 时记成功，回合结束时未通过的目标计失败。rise 在通过后 1.5 s 检查基座是否高于 0.32 m，邻板过近时取消。failure 和 path 只统计已结束的回合，短评估易偏向提前失败的回合，建议覆盖多个 40 s 回合。空样本指标不会显示。

## 实现边界

- SCAN 使用 GPU 折线段定时参考和位置反馈，航向误差超过 0.8 rad 时冻结路径并原地转向，限速 1.2、0.35 m/s 和 0.6 rad/s。它不运行 ROS 或真实 B 样条优化器。抵达最终目标后静止 1.5 s 再重置。
- mdp/scan_course.py 定义场景比例和尺寸库。平板宽 3 m，长和厚度用预建尺寸配对，位置、角度、底部净空及尺寸顺序在重置时采样。折线路径给转弯保留间距。无立柱。
- scan_env.py 使用 Isaac Lab 加权求和奖励，包含弱自然站姿偏好和原地漂移惩罚。Critic 输入为无噪声本体、187 点局部净空、5 个接触位。Actor 无特权输入。
- agents/visual_ppo.py 使用按环境分批的连续序列，跨 rollout 保留隐状态，按 done 清零。KL 超过 0.015 后本轮停止 Actor 更新。CNN、GRU/Actor、Critic 学习率分别为 3e-6、1e-5、3e-4。

离线回归检查可运行 /workspace/isaaclab/_isaac_sim/python.sh scripts/rsl_rl/check_visual_ppo.py。

## V2 从第 1000 轮继续

```bash
cd /workspace/go2_demo
set -o pipefail
./run_visual_ppo_v2.sh 2>&1 | tee "visual_ppo_v2_$(date +%Y%m%d_%H%M%S).log"
```

默认从 logs/visual_ppo/20261227_124256_542801/model_1000.pt 加载，L1 第 1001 轮开始更新 Actor，目标总轮数 3000。V1 的预热已完成。保留 Actor、Critic、Adam 状态与等级，首次切换时将动作标准差重设为 0.05 并清空该参数的 Adam 动量和旧指标窗口。旧训练和部署文件保持原样。CNN、GRU、动作头学习率 1e-6、5e-6、1e-5，标准差下限 0.015，熵系数 0.0002。课程门槛保持不变。

V2 目录为 logs/visual_ppo_v2/时间戳，每 100 轮保存一次。再次续训时显式选择 V2 的完整 checkpoint，保留其已经学习的标准差和指标窗口。不带 --resume 会重新从第 1000 轮开始。

```bash
RUN=/workspace/go2_demo/logs/visual_ppo_v2/实际目录
./run_visual_ppo_v2.sh --resume "$RUN/model_1400.pt" --iterations 3000
./run_visual_ppo_v2.sh --checkpoint "$RUN/actor_latest.pt" --level 1 --eval_steps 4000
/workspace/isaaclab/_isaac_sim/python.sh -m tensorboard.main --logdir logs/visual_ppo_v2
```

V2 在板底低于 0.44 m、板前 1.1 m 到板后 0.4 m 的区域关闭正常高度偏好，横向另留 0.18 m。沿板法线按正向指令奖励新增的有效进度，权重 0.2，往返不重复计算。基座从板前沿进入、持续在板宽内并超过后沿 0.35 m 且当步未异常终止，单块板一次奖励 0.8。Actor 无新增观测。

Task/pass 仍按所有已判定目标计算，V2 对正面穿越的判定更严格。Task/basic_pass 与 Task/scan_pass 分组，approach_rate、enter_rate 和 pass_given_enter 区分未到达、未进入和入板后失败。Task/failure 下各原因占异常终止总数的比例，可能同时触发多个原因。位置由基座中心所在板区判断。before_plate 包括尚未通过所有目标且当前不在板下的情况。metrics.jsonl 包含样本分母。

每 200 轮用相同场景随机种子、当前课程、无动作采样噪声评估 2000 步，记录 Eval 和 eval.jsonl，评估前后重置环境及 GRU，不参与 PPO 更新和升级门槛。--eval_interval 0 关闭，--eval_length 调整长度。定期评估与带噪训练统计应在相同等级内分别比较。

### 单独调整 L1 升级失败率

--l1_failure_limit 0.10 仅将 L1 进入 L2 的全局异常终止率上限从 5% 调到 10%，保留其余指标、最早升级时间和 L2/L3 的 3%/2%。每次启动需显式传入，默认仍为 5%。从完整 V2 权重续训会恢复指标窗口。--schedule_only 会跳过全部性能门槛，--level 只用于固定等级。

Task/failure/open 的分母是所有异常终止，Task/failure_rate/no_plate 和 Task/failure_rate/plate 的分母分别是无板和有板场景的已结束回合。failure_rate 和 tilt_rate 下各指令模式也以该模式结束回合为分母。新增指标只统计更新代码后新采集的样本，查看 metrics.jsonl 的 counts 获取样本量。

### 从第 1800 轮切换到 L3

```bash
cd /workspace/go2_demo
./run_visual_ppo_v2_l3.sh
```

该脚本通过 --resume logs/visual_ppo_v2/20261227_150301_026488/model_1800.pt --start_level 3 从 L3 第 1801 轮开始，默认训练至总计 3000 轮。保留策略、Critic、动作标准差和优化器，清空 L2 的统计窗口。使用新时间戳目录，原训练进程不会由脚本停止。L3 最早第 2200 轮按原有门槛判断是否升级 L4。

后续中断时请用 ./run_visual_ppo_v2.sh --resume 新目录/model_轮数.pt，保留已保存的课程级别。--start_level 仅指定起始等级，--level 会锁定等级，二者互斥。
