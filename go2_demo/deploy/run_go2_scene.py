"""Go2 ROS scene standalone runner v4: direct physics stepping at 200Hz.

Usage: /isaac-sim/python.sh run_go2_scene.py [--seconds 120] [--scene path] [--gui]

架构（2026-10-08 摔倒根因的最终修复）：
- v1-v3 的 `app.update()` 循环里，Kit 主循环每 update 只前进 1/60s，图节点
  OnPhysicsStep 每帧只触发一次 → joint_states/odom/clock 全被压到 60Hz，
  控制器按消息数 decimation=4 出拍 → 策略实际 15Hz（训练 50Hz），动态必摔。
  （kit-loop 手动步长/timeline timecodes 各旋钮在带 stage 的 standalone 里
   实测要么被 open_stage 重置、要么把 timeline 冻住，均不可用。）
- Isaac Lab 训练/play 的真实做法：不跑 app.update 渲染循环，直接
  `physics_context._step()` 按 physics_dt 步物理（本场景 1/200s），物理步
  事件同步触发 OG 图（OnPhysicsStep → joint_states/odom/clock 发布器），
  因此 ROS 边界严格 200Hz，与训练 sim.dt=0.005 完全同拍。
- --gui 模式每 4 个物理步补一次 app.update 刷视口（仅观看用，不影响物理）。
"""
import argparse
import time

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=120.0,
                    help="simulation seconds to run (physics dt = 1/200)")
parser.add_argument("--scene", type=str,
                    default="/workspace/go2_demo/deploy/go2_ros_tutorial.usda")
parser.add_argument("--gui", action="store_true",
                    help="open a viewport window (default: headless)")
parser.add_argument("--render-every", type=int, default=4,
                    help="app.update() every N physics steps in --gui mode")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": not args.gui})

import omni.graph.core as og
import omni.timeline
import omni.usd
from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.ros2.bridge")
enable_extension("omni.graph.bundle.action")
simulation_app.update()

ctx_usd = omni.usd.get_context()
ok = ctx_usd.open_stage(args.scene)
simulation_app.update()
# payload（go2.usd 引用）组合是异步的：只 update 一次时 Traverse 看不到
# /World/go2/**/collisions/**（实测要 ~5 拍），后面材质绑定会静默绑 0 个 →
# 脚底跑 PhysX 默认摩擦(~0.5)而非训练的 1.0/1.0 → 静站打滑倾覆
for _ in range(6):
    simulation_app.update()
print("open_stage ok:", ok, flush=True)

# 关键顺序：先开场景、后建 SimulationContext（构造时接管当前 stage 并把
# physics_dt/rendering_dt 全套设好；反过来先建 context 再换 stage 会把
# physics context 打废，set_physics_dt 报 "physics scene path is invalid"）
from isaacsim.core.api import SimulationContext
sim_ctx = SimulationContext(physics_dt=1.0 / 200.0, rendering_dt=1.0 / 200.0)
print(f"SimulationContext: physics_dt={sim_ctx.get_physics_dt()}, "
      f"rendering_dt={sim_ctx.get_rendering_dt()}", flush=True)

graphs = og.get_all_graphs()
print("instantiated graphs:", len(graphs), flush=True)

# ---- 复刻 Isaac Lab init_state: 先 play(实例化 PhysX) → 暂停物理 → 摆蹲姿 → 恢复 ----
# (直腿位形下 URDF 碰撞体在膝关节处相互重叠; 自碰撞开启时初始重叠会被
#  PhysX 暴力分离弹飞。训练时 Isaac Lab 在第一步物理前用 API 置关节。)
timeline = omni.timeline.get_timeline_interface()

# ---- 绑定机器人摩擦材质（对齐训练 robot spawn material 1.0/1.0/multiply）----
# 训练时 Isaac Lab 的 spawn 流程会给机器人刷材质；本场景引用同一 go2.usd 但
# 没有这步，脚底会跑 PhysX 默认摩擦(~0.5)→打滑。运行时遍历绑定 collisions
# 子树（Xform 与 mesh 都绑，material:binding 向下继承到碰撞体）。
import omni.usd as _omni_usd
from pxr import Sdf as _Sdf
_stage = _omni_usd.get_context().get_stage()
_n = 0
for _p in _stage.Traverse():
    _ps = _p.GetPath().pathString
    if not _ps.startswith('/World/go2'):
        continue
    is_col_dir = _ps.endswith('/collisions')
    is_mesh_under = '/collisions/' in _ps and _p.GetTypeName() in (
        'Mesh', 'Sphere', 'Cube', 'Cylinder', 'Capsule', 'Cone', 'Plane')
    if is_col_dir or is_mesh_under:
        _p.CreateRelationship('material:binding:physics').SetTargets(
            [_Sdf.Path('/World/RobotMaterial')])
        _n += 1
print(f"bound RobotMaterial to {_n} collision prims", flush=True)
if _n == 0:
    print("!! WARNING: RobotMaterial bound to 0 prims —— /World/go2/**/collisions "
          "子树为空（go2.usd 引用链的碰撞网格可能没组合出来，见 deploy 笔记）。"
          "脚底将使用 PhysX 默认摩擦。", flush=True)

# ---- 对齐训练 rigid_props.max_depenetration_velocity=1.0 ----
# PhysX 默认去穿透分离速度很大：任何穿透（控制器停机后腿撑不住陷入地面、
# 出生重叠等）都会被暴力弹飞——"停机后从地面弹跳"的来源。
from pxr import PhysxSchema as _PhysxSchema
from pxr import UsdPhysics as _UsdPhysics
_n_rb = 0
for _p in _stage.Traverse():
    if not _p.GetPath().pathString.startswith('/World/go2'):
        continue
    if _p.HasAPI(_UsdPhysics.RigidBodyAPI):
        _PhysxSchema.PhysxRigidBodyAPI.Apply(_p).CreateMaxDepenetrationVelocityAttr(1.0)
        _n_rb += 1
print(f"set maxDepenetrationVelocity=1.0 on {_n_rb} rigid bodies", flush=True)

timeline.play()
print("timeline playing", flush=True)

import carb
_settings = carb.settings.get_settings()
_settings.set_bool("/physics/paused", True)
simulation_app.update()          # 让 PhysX 在暂停状态下实例化
try:
    import numpy as np
    enable_extension("isaacsim.core.prims")
    simulation_app.update()
    from isaacsim.core.prims.impl.articulation import Articulation as CoreArticulation
    art = CoreArticulation("/World/go2/base")
    art.initialize()
    names = list(art.dof_names)
    pos = np.zeros(len(names))
    for i, n in enumerate(names):
        if 'thigh' in n: pos[i] = 0.8
        elif 'calf' in n: pos[i] = -1.5
    art.set_joint_positions(pos)
    art.set_joint_velocities(np.zeros(len(names)))
    # 关键：驱动目标也要钉到蹲姿。USD 里 drive targetPosition=0（直腿零位），
    # 隐式位置驱动会在控制器第一条命令（DDS 往返 ~10-30ms）到达前以 kp=25
    # 全速把腿拽直（实测 15ms 内 thigh 0.8→0.09），出生即爆冲——策略看到
    # 的第一眼就是直腿残局。训练时 Isaac Lab 从第 0 步就施加 default 目标。
    art.set_joint_position_targets(pos)
    print(f"joints initialized to crouch (targets too): {names}", flush=True)
except Exception as e:
    print(f"joint init FAILED (falling back to straight legs): {e}", flush=True)
finally:
    _settings.set_bool("/physics/paused", False)

# ---- 主循环：直接步物理（每步 5ms，物理步事件驱动 OG 图 → ROS 200Hz）----
# GUI 的暂停/停止按钮只作用于 timeline；手动 _step 会绕过它，所以这里必须
# 主动轮询状态：暂停时不再步物理（此时可在视口里拖动机器人），停止则退出。
physics = sim_ctx._physics_context
dt = sim_ctx.get_physics_dt()
total_steps = int(args.seconds / dt)
t0 = time.time()
step = 0
while step < total_steps:
    if timeline.is_stopped():
        print("timeline stopped (GUI stop button); exiting run loop", flush=True)
        break
    # omni.timeline 1.0.14 无 is_paused()：stopped 已在上面 break，此处
    # not is_playing() 即"暂停中"
    if not timeline.is_playing():
        # 暂停中：保持 UI 响应（可拖动），不步物理、不计步数
        simulation_app.update()
        time.sleep(0.05)
        continue
    physics._step(current_time=sim_ctx.current_time)
    step += 1
    if args.gui and step % args.render_every == 0:
        simulation_app.update()
    if step % 4000 == 0:
        sim_t = step * dt
        print(f"~{step} physics steps, sim {sim_t:.1f}s, "
              f"wall {time.time()-t0:.0f}s ({sim_t/(time.time()-t0):.2f}x RT)", flush=True)

print(f"run loop finished: {step} steps = {step * dt:.1f}s sim, "
      f"wall {time.time()-t0:.0f}s — closing (this is a NORMAL exit, "
      f"increase --seconds to run longer)", flush=True)
timeline.stop()
simulation_app.close()
print("done", flush=True)
