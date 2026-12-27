# Go2 部署环境：代码建场景 + 代码建图（仿 isaac-go2-ros2-isaacsim-4.5/go2/go2_env.py）
# 2026-10-10
#
# 与那套 repo 的差异（为什么这么改）：
# - 本机 Isaac Sim 5.1 kit python=3.11，Jazzy rclpy=cp312，in-process rclpy 不可用
#   → ROS 边界全部走 C++ bridge 的 OmniGraph（og.Controller 代码创建，不手写 usda）
# - 频率仿 Isaac Lab 配置语义：sim.dt=1/200（物理 200Hz）、decimation=4（策略拍
#   50Hz）。物理 dt 由 SimulationContext 在运行时显式下发——不经 USD 元数据，
#   从根上规避 go2_deployment.md「10-10 晚」记录的 PhysxSceneAPI tSPS init 坑。
# - 三种模式（--mode）：
#   inproc   = go2_deployment.md 十三节终极方案（2026-10-11 实现）：obs 组装
#              （Fabric 真值）→ GRU 策略推理（50Hz）→ DCMotor τ（每物理步用最新
#              q,q̇ 重算，q* 拍内保持）→ set_joint_efforts，全部在本进程内完成，
#              = play.py 零延迟同构；ROS 只剩 /cmd_vel 进（SubscribeTwist 迷你图）
#              与遥测出，不在环内。驱动增益 author 成 0/0/1e9（= Isaac Lab 显式
#              驱动写进 sim 的值：effort_limit_sim 默认 1e9，力矩限幅在软件模型）。
#   external = 旧行为：go2_fullbody_controller 经 ROS 发 /joint_command，隐式
#              位置驱动（25/0.5/23.5），decimation 由控制器消息计数承担。
#   hybrid   = 外部指令 + 进程内显式力矩（2026-10-11 新增）：外部控制器照常经
#              /joint_command 发 q*（setpoint，容忍 DDS 延迟），本进程每物理步
#              读图缓存目标、用最新 (q,q̇) 重算 DCMotor τ → set_joint_efforts
#              （力矩环零延迟 = play 同构）。控制器上线前用蹲姿目标显式 hold
#              （无方案A塌落窗口）。用于隔离"隐式驱动模型"与"DDS obs 延迟"两变量。
#
# 启动：./run_lab_env.sh [--seconds 600] [--gui] [--render_every 4]
#                    [--mode inproc|external|hybrid] [--policy <pt>] [--height-cmd 0.37]
#   （wrapper 负责 bridge .so 的 LD_LIBRARY_PATH / RMW / unset ISAACSIM_ROOT_PATH）

import argparse
import math
import random

parser = argparse.ArgumentParser()
parser.add_argument('--gui', action='store_true', help='GUI 模式（默认无头）')
parser.add_argument('--seconds', type=float, default=600.0)
parser.add_argument('--render_every', type=int, default=4, help='GUI 下每 N 个物理步渲染一帧')
parser.add_argument('--mode', choices=['inproc', 'external', 'hybrid'], default='inproc',
                    help='inproc=进程内策略（默认）；external=外部控制器+隐式位置驱动（旧行为）；'
                         'hybrid=外部控制器出 q* + 进程内显式 DCMotor 力矩')
parser.add_argument('--policy',
                    default='/workspace/go2_demo/logs/visual_ppo_v2/20261227_161051_994175/actor_latest.pt',
                    help='视觉 GRU 学生权重（PyTorch state_dict）')
parser.add_argument('--height-cmd', type=float, default=0.35,
                    help='旧 AER 策略的 height_command；视觉学生不使用')
parser.add_argument('--train-scene', action=argparse.BooleanOptionalAction, default=False,
                    help='默认关闭（使用与 go2_lab_env.py 相同的随机桌板+方柱）；--train-scene 才使用固定双平板')
parser.add_argument('--cmd-vx', type=float, default=1.0, help='视觉学生固定前向速度指令 (body x)')
parser.add_argument('--cmd-vy', type=float, default=0.0, help='视觉学生固定横向速度指令 (body y)')
parser.add_argument('--cmd-wz', type=float, default=0.0, help='视觉学生固定 yaw rate 指令')
parser.add_argument('--yaw-mode', choices=['heading', 'rate'], default='heading',
                    help='fixed 模式：heading 保持零航向，rate 直接使用 --cmd-wz')
parser.add_argument('--cmd-source', choices=['fixed', 'ros'], default='ros',
                    help='fixed=使用 --cmd-vx/vy/wz 固定指令（默认）；ros=从 /cmd_vel 读取')
parser.add_argument('--dump-depth', action='store_true', help='保存首个有效深度帧到 /tmp/deploy_depth.npy')
parser.add_argument('--spawn-x', type=float, default=-6.0,
                    help='部署机器人出生世界 x（相对训练平板；plate center 2.5）')
parser.add_argument('--plate-gap', type=float, default=10.0,
                    help='前后两块平板之间的沿 x 净间距（m）')
parser.add_argument('--origin-x', type=float, default=1.0,
                    help='已废弃（base_root_pos 已删除）；保留仅为兼容旧启动参数')
parser.add_argument('--origin-y', type=float, default=0.0)
# 障碍物场景（仿 SCAN-Planner table_scene_node.cpp：随机薄桌板 + 方形立柱）
parser.add_argument('--obstacles', action=argparse.BooleanOptionalAction, default=True,
                    help='非 train-scene 时是否生成桌板+方柱障碍物')
parser.add_argument('--obstacle-seed', type=int, default=127)
parser.add_argument('--scene-x-min', type=float, default=-5.0)
parser.add_argument('--scene-x-max', type=float, default=7.0)
parser.add_argument('--scene-y-min', type=float, default=-3.5)
parser.add_argument('--scene-y-max', type=float, default=3.5)
parser.add_argument('--spawn-clear-radius', type=float, default=1.2,
                    help='出生点周围保留空地半径（m）')
parser.add_argument('--table-count', type=int, default=4)
parser.add_argument('--table-length-min', type=float, default=1.0)
parser.add_argument('--table-length-max', type=float, default=2.0)
parser.add_argument('--table-width-min', type=float, default=0.5)
parser.add_argument('--table-width-max', type=float, default=1.0)
parser.add_argument('--table-height-min', type=float, default=0.3)
parser.add_argument('--table-height-max', type=float, default=0.5)
parser.add_argument('--table-thickness', type=float, default=0.15)
parser.add_argument('--table-clearance', type=float, default=0.36,
                    help='随机桌板底面离地间隙（m），保持固定')
parser.add_argument('--prism-count', type=int, default=12)
parser.add_argument('--prism-width-min', type=float, default=0.2)
parser.add_argument('--prism-width-max', type=float, default=0.8)
parser.add_argument('--prism-height-min', type=float, default=2.0)
parser.add_argument('--prism-height-max', type=float, default=2.0)
args_cli, _ = parser.parse_known_args()

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": not args_cli.gui})

# ---------------- Isaac Lab 风格的 env 配置（对应 go2_env.py __post_init__） ----------------
SIM_DT = 1.0 / 200.0        # self.sim.dt = 0.005 → 物理 200Hz
DECIMATION = 4              # 策略拍 200/4 = 50Hz（对齐 go2_demo 训练配置）
ROBOT_USD = '/workspace/go2_demo/source/go2_demo/go2_demo/assets/robot/unitree_model/Go2/usd/go2_test.usd'
ROBOT_PRIM = '/World/go2'
BASE_PRIM = '/World/go2/base'
SPAWN_Z = 0.38              # 训练 init_state 出生高度
SPAWN_X = args_cli.spawn_x  # 部署测试出生 x（相对训练 plate 原点需配合 --origin-x 1.0）
# 驱动增益：external=隐式位置驱动（对齐训练 DCMotor 标称）；inproc/hybrid=显式
# 力矩（set_joint_efforts 要求 stiffness/damping 归零；maxForce=1e9 = Isaac Lab
# 对显式驱动写进 sim 的 effort_limit_sim 默认，力矩限幅由进程内 DCMotor 模型做）
if args_cli.mode in ('inproc', 'hybrid'):
    DRIVE_KP, DRIVE_KD, DRIVE_MAX_FORCE = 0.0, 0.0, 1.0e9
else:
    DRIVE_KP, DRIVE_KD, DRIVE_MAX_FORCE = 25.0, 0.5, 23.5
CROUCH = {'thigh': 0.8, 'calf': -1.5}   # hip 0（rad；Articulation API 走弧度）

import time
import numpy as np
import omni
import carb
import omni.usd
import omni.timeline
import omni.graph.core as og
from pxr import Sdf, Gf, UsdPhysics, PhysxSchema
import isaaclab.sim as sim_utils


def _load_visual_student_class():
    """Load VisualGRUStudent directly from the repo (avoid go2_demo.tasks init)."""
    import importlib.util
    path = (
        '/workspace/go2_demo/source/go2_demo/go2_demo/tasks/manager_based/'
        'go2_demo/agents/visual_student.py'
    )
    spec = importlib.util.spec_from_file_location('go2_visual_student', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.VisualGRUStudent


def enable_extension(name):
    try:
        from isaacsim.core.utils.extensions import enable_extension as _enable
        _enable(name)
    except Exception:
        ext_mgr = omni.kit.app.get_app().get_extension_manager()
        if not ext_mgr.set_extension_enabled_immediate(name, True):
            print(f'!! extension enable failed: {name}', flush=True)


# 图要用的扩展先开（bundle.action=OnPhysicsStep 等；bridge=C++ ROS 节点）
for ext in ('omni.graph.bundle.action', 'omni.graph.core',
            'isaacsim.core.nodes', 'isaacsim.ros2.bridge', 'isaacsim.sensors.camera'):
    enable_extension(ext)
for ext in ('isaacsim.sensors.physx', 'isaacsim.sensors.physics'):
    try:
        enable_extension(ext)
    except Exception:
        pass
simulation_app.update()

# ---------------- 建场景（等价物：go2_ros_tutorial.usda 的场景部分） ----------------
ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
simulation_app.update()

from pxr import UsdGeom, UsdLux, UsdShade

world = UsdGeom.Xform.Define(stage, '/World')
UsdGeom.SetStageUpAxis(stage, 'Z')
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

# 地面：无限 Plane + 碰撞 + 摩擦材质 1.0/1.0/multiply（对齐训练地面）
def _physics_material(path, dyn=1.0, stat=1.0, rest=0.0):
    mat = UsdShade.Material.Define(stage, path)
    UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    mp = mat.GetPrim()
    # 属性名与 go2_ros_tutorial.usda 的材质逐字一致（该版绑定无 Create*Attr API）
    mp.CreateAttribute('physics:dynamicFriction', Sdf.ValueTypeNames.Float).Set(dyn)
    mp.CreateAttribute('physics:staticFriction', Sdf.ValueTypeNames.Float).Set(stat)
    mp.CreateAttribute('physics:restitution', Sdf.ValueTypeNames.Float).Set(rest)
    mp.CreateAttribute('physics:frictionCombineMode', Sdf.ValueTypeNames.Token).Set('multiply')
    mp.CreateAttribute('physics:restitutionCombineMode', Sdf.ValueTypeNames.Token).Set('multiply')
    return mat


ground = UsdGeom.Plane.Define(stage, '/World/Ground/CollisionPlane')
UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
mat_g = _physics_material('/World/GroundMaterial')
ground.GetPrim().CreateRelationship('material:binding:physics').SetTargets(
    [Sdf.Path('/World/GroundMaterial')])

# 深度相机渲染需要可见地面；FlatGrid.usd 缺失时碰撞平面不一定出现在深度图里。
# 加一块大薄立方体作为纯视觉地面（不挂 CollisionAPI），顶面 z=0。
vg = UsdGeom.Cube.Define(stage, '/World/Ground/VisualCube')
vg.CreateSizeAttr(1.0)
vgp = vg.GetPrim()
vgp.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set((0.0, 0.0, -0.005))
vgp.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Double3).Set((200.0, 200.0, 0.01))
vgp.CreateAttribute('xformOpOrder', Sdf.ValueTypeNames.TokenArray).Set(
    ['xformOp:translate', 'xformOp:scale'])

# 地面可视化：本地 FlatGrid.usd 已缺失，改用下面的 VisualCube（可见几何）供深度相机渲染。

UsdLux.DomeLight.Define(stage, '/World/DomeLight').CreateIntensityAttr(750.0)

# 物理场景（不 author timeStepsPerSecond——dt 由 SimulationContext 运行时下发）
phys_scene = UsdPhysics.Scene.Define(stage, '/World/PhysicsScene')
# 该版 Scene schema 是 direction+magnitude；直接按 usda 同名属性 author 更稳
phys_scene.GetPrim().CreateAttribute(
    'physics:gravity', Sdf.ValueTypeNames.Vector3f).Set((0.0, 0.0, -9.81))

# ---------------- 障碍物（仿 SCAN-Planner table_scene_node.cpp） ----------------
# 两类静态障碍物：
#   1) 无腿薄桌板：顶面高度 table_height、厚度 table_thickness、随机 yaw；
#      底面高度 = height - thickness，可约束 Go2 高度/下蹲通过。
#   2) 方形立柱：从地面 z=0 到 prism_height，宽度随机，用于绕障。
# 全部是静态 CollisionAPI 盒子（不挂 RigidBodyAPI），不参与重力。
def _obstacle_box(path, cx, cy, yaw, sx, sy, sz, z_center, material_path):
    xf = UsdGeom.Xform.Define(stage, path)
    prim = xf.GetPrim()
    prim.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set(
        (float(cx), float(cy), float(z_center)))
    prim.CreateAttribute('xformOp:orient', Sdf.ValueTypeNames.Quatd).Set(
        Gf.Quatd(math.cos(0.5 * yaw), Gf.Vec3d(0.0, 0.0, math.sin(0.5 * yaw))))
    prim.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Double3).Set(
        (float(sx), float(sy), float(sz)))
    prim.CreateAttribute('xformOpOrder', Sdf.ValueTypeNames.TokenArray).Set(
        ['xformOp:translate', 'xformOp:orient', 'xformOp:scale'])
    cube = UsdGeom.Cube.Define(stage, path + '/Collision')
    cube.CreateSizeAttr(1.0)
    cprim = cube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(cprim)
    cprim.CreateRelationship('material:binding:physics').SetTargets(
        [Sdf.Path(material_path)])
    return xf


if args_cli.train_scene:
    _physics_material('/World/ObstacleMaterial')
    # 前后两块平板：第一块保持训练同款位置（中心 x=2.5，相对训练 plate 原点偏移 1.0），
    # 第二块在其后，按 --plate-gap 净间距沿 +x 排列。板底保持 0.34 m（地面不变），
    # 厚度 0.20 m，因此板顶变为 0.54 m。
    _plate_len = 1.2
    _plate_width = 3.0
    _plate_thick = 0.12
    _plate_bottom = 0.35
    _plate_z = _plate_bottom + 0.5 * _plate_thick
    _plate0_x = 2.5
    _plate1_x = _plate0_x + _plate_len + args_cli.plate_gap
    _obstacle_box('/World/Obstacles/TrainPlate_0', _plate0_x, 0.0, 0.0,
                  _plate_len, _plate_width, _plate_thick, _plate_z, '/World/ObstacleMaterial')
    _obstacle_box('/World/Obstacles/TrainPlate_1', _plate1_x, 0.0, 0.0,
                  _plate_len, _plate_width, _plate_thick, _plate_z, '/World/ObstacleMaterial')
    print(f'train-scene: two fixed plates center_x=({_plate0_x:.2f}, {_plate1_x:.2f}) '
          f'gap={args_cli.plate_gap:.2f}m size=({_plate_len:.2f}x{_plate_width:.2f}x{_plate_thick:.2f}) '
          f'z_top={_plate_bottom + _plate_thick:.2f} z_bottom={_plate_bottom:.2f}, no prisms', flush=True)
elif args_cli.obstacles:
    _physics_material('/World/ObstacleMaterial')
    rng = random.Random(args_cli.obstacle_seed)
    x_min, x_max = sorted((args_cli.scene_x_min, args_cli.scene_x_max))
    y_min, y_max = sorted((args_cli.scene_y_min, args_cli.scene_y_max))
    thickness = max(0.01, args_cli.table_thickness)
    placed = []  # (cx, cy, footprint_radius)

    def _u(lo, hi):
        lo, hi = sorted((lo, hi))
        return lo if hi <= lo else rng.uniform(lo, hi)

    def _can_place(cx, cy, radius, margin):
        if math.hypot(cx, cy) < args_cli.spawn_clear_radius + radius:
            return False
        for ox, oy, orad in placed:
            if math.hypot(cx - ox, cy - oy) < radius + orad + margin:
                return False
        return True

    tables_placed = 0
    for i in range(max(0, args_cli.table_count)):
        length = _u(args_cli.table_length_min, args_cli.table_length_max)
        width = _u(args_cli.table_width_min, args_cli.table_width_max)
        yaw = rng.uniform(-math.pi, math.pi)
        radius = 0.5 * math.hypot(length, width) + 0.20
        if x_min + radius > x_max - radius or y_min + radius > y_max - radius:
            print(f'!! obstacle skip: scene region too small for table {i}', flush=True)
            continue
        for _ in range(500):
            cx = _u(x_min + radius, x_max - radius)
            cy = _u(y_min + radius, y_max - radius)
            if not _can_place(cx, cy, radius, 0.20):
                continue
            # 固定离地间隙 0.34 m；table 厚度 0.15 m → 顶面 0.49 m。
            z_bottom = max(0.0, args_cli.table_clearance)
            z_top = z_bottom + thickness
            path = f'/World/Obstacles/Table_{tables_placed}'
            _obstacle_box(path, cx, cy, yaw, length, width, thickness,
                          0.5 * (z_top + z_bottom), '/World/ObstacleMaterial')
            placed.append((cx, cy, radius))
            print(f'  Table_{tables_placed}: center=({cx:.2f},{cy:.2f}) yaw={yaw:.2f} '
                  f'size=({length:.2f}x{width:.2f}x{thickness:.2f}) '
                  f'z_top={z_top:.2f} z_bottom={z_bottom:.2f}', flush=True)
            tables_placed += 1
            break

    prisms_placed = 0
    for i in range(max(0, args_cli.prism_count)):
        width = _u(args_cli.prism_width_min, args_cli.prism_width_max)
        height = _u(args_cli.prism_height_min, args_cli.prism_height_max)
        radius = 0.5 * math.sqrt(2.0) * width + 0.15
        if x_min + radius > x_max - radius or y_min + radius > y_max - radius:
            print(f'!! obstacle skip: scene region too small for prism {i}', flush=True)
            continue
        for _ in range(500):
            cx = _u(x_min + radius, x_max - radius)
            cy = _u(y_min + radius, y_max - radius)
            if not _can_place(cx, cy, radius, 0.15):
                continue
            z_top = max(height, 0.05)
            path = f'/World/Obstacles/Prism_{prisms_placed}'
            _obstacle_box(path, cx, cy, 0.0, width, width, z_top,
                          0.5 * z_top, '/World/ObstacleMaterial')
            placed.append((cx, cy, radius))
            print(f'  Prism_{prisms_placed}: center=({cx:.2f},{cy:.2f}) '
                  f'size=({width:.2f}x{width:.2f}) z_top={z_top:.2f}', flush=True)
            prisms_placed += 1
            break

    print(f'obstacles: {tables_placed}/{args_cli.table_count} tables, '
          f'{prisms_placed}/{args_cli.prism_count} prisms '
          f'(seed={args_cli.obstacle_seed}, region x=[{x_min:.2f},{x_max:.2f}], '
          f'y=[{y_min:.2f},{y_max:.2f}], spawn_clear={args_cli.spawn_clear_radius:.2f}m, '
          f'table_thickness={args_cli.table_thickness:.2f}, table_clearance={args_cli.table_clearance:.2f})',
          flush=True)

# 机器人：引用训练用 go2.usd（ ArticulationRoot 在 /World/go2/base 子 prim 上）
robot = UsdGeom.Xform.Define(stage, ROBOT_PRIM)
robot.GetPrim().GetReferences().AddReference(ROBOT_USD)
# 直接 author xform ops（usda 同款写法）：reference 会把 payload 根 prim 的
# xformOpOrder 组合上来，XformCommonAPI.SetTranslate 对它报 "incompatible
# xformable" 并静默失败 → 机器人留在 z=0 半埋地里（10-10 GUI 实踩）
rp = robot.GetPrim()
rp.CreateAttribute('xformOp:translate', Sdf.ValueTypeNames.Double3).Set((SPAWN_X, 0.0, SPAWN_Z))
rp.CreateAttribute('xformOp:orient', Sdf.ValueTypeNames.Quatd).Set(
    Gf.Quatd(1.0, Gf.Vec3d(0.0, 0.0, 0.0)))
rp.CreateAttribute('xformOp:scale', Sdf.ValueTypeNames.Double3).Set((1.0, 1.0, 1.0))
rp.CreateAttribute('xformOpOrder', Sdf.ValueTypeNames.TokenArray).Set(
    ['xformOp:translate', 'xformOp:orient', 'xformOp:scale'])

# payload 引用组合是异步的：不多 update 几拍，Traverse 看不到 /World/go2/**
# 的碰撞/关节子树（runner 实测 ~5 拍，材质绑定会静默绑 0 个）
for _ in range(8):
    simulation_app.update()
print('scene built; go2 payload composed', flush=True)

# 关节驱动增益覆盖（对齐 DCMotor 标称；go2.usd 自带增益偏大）
n_drive = 0
for p in stage.Traverse():
    if not p.GetPath().pathString.startswith('/World/go2/joints'):
        continue
    if p.HasAPI(UsdPhysics.DriveAPI):
        d = UsdPhysics.DriveAPI.Get(p, 'angular')
        d.GetStiffnessAttr().Set(DRIVE_KP)
        d.GetDampingAttr().Set(DRIVE_KD)
        d.GetMaxForceAttr().Set(DRIVE_MAX_FORCE)
        n_drive += 1
print(f'drive gains kp={DRIVE_KP} kd={DRIVE_KD} maxForce={DRIVE_MAX_FORCE} on {n_drive} joints', flush=True)
if n_drive != 12:
    print(f'!! WARNING: expected 12 joints, got {n_drive}', flush=True)

# 机器人摩擦材质：绑定 collisions 子树（训练时 Isaac Lab spawn 会刷 1.0/1.0/
# multiply，裸引用没有 → 脚底跑 PhysX 默认 ~0.5 会打滑）
mat_r = _physics_material('/World/RobotMaterial')
n_mat = 0
for p in stage.Traverse():
    ps = p.GetPath().pathString
    if not ps.startswith('/World/go2'):
        continue
    if ps.endswith('/collisions') or ('/collisions/' in ps and p.GetTypeName() in (
            'Mesh', 'Sphere', 'Cube', 'Cylinder', 'Capsule', 'Cone', 'Plane')):
        p.CreateRelationship('material:binding:physics').SetTargets(
            [Sdf.Path('/World/RobotMaterial')])
        n_mat += 1
print(f'RobotMaterial bound to {n_mat} collision prims', flush=True)
if n_mat == 0:
    print('!! WARNING: 0 collision prims bound —— payload 未组合完，脚底将默认摩擦', flush=True)

# 刚体属性：sleepThreshold=0（根治休眠冻结）+ maxDepenetrationVelocity=1
# （对齐训练 rigid_props.max_depenetration_velocity，防穿透弹飞）；base 上
# 自碰撞开启 + 迭代次数（对齐 usda / 训练）
n_rb = 0
for p in stage.Traverse():
    if not p.GetPath().pathString.startswith('/World/go2'):
        continue
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(p)
        rb.CreateSleepThresholdAttr(0.0)
        rb.CreateMaxDepenetrationVelocityAttr(1.0)
        n_rb += 1
print(f'sleepThreshold=0 + maxDepenetrationVelocity=1 on {n_rb} rigid bodies', flush=True)

base_prim = stage.GetPrimAtPath(BASE_PRIM)
if base_prim.IsValid() and base_prim.HasAPI(UsdPhysics.ArticulationRootAPI):
    art_api = PhysxSchema.PhysxArticulationAPI.Apply(base_prim)
    art_api.CreateEnabledSelfCollisionsAttr(True)
    art_api.CreateSolverPositionIterationCountAttr(4)
    art_api.CreateSolverVelocityIterationCountAttr(0)

# IMU 传感器：identity 朝向挂 base 下（对齐 usda /World/go2/base/imu/Imu_Sensor）
imu_prim = stage.DefinePrim(BASE_PRIM + '/imu/Imu_Sensor', 'IsaacImuSensor')
imu_prim.CreateAttribute('sensorPeriod', Sdf.ValueTypeNames.Float).Set(-1.0)
imu_prim.CreateAttribute('enabled', Sdf.ValueTypeNames.Bool).Set(True)
for w in ('angularVelocityFilterWidth', 'linearAccelerationFilterWidth', 'orientationFilterWidth'):
    imu_prim.CreateAttribute(w, Sdf.ValueTypeNames.Int).Set(1)
xapi = UsdGeom.XformCommonAPI(imu_prim)
xapi.SetTranslate((0.02557, 0.0, -0.04232))
print('IMU sensor prim created', flush=True)

# ---------------- 训练同款前置深度相机 ----------------
# 64x48, horizontal FOV 85.17°, vertical FOV 90°, depth max 2.5 m, base 系 (0.45,0,0.04),
# 向下俯 20°；父节点 /World/go2/base，和训练 Camera offset 对齐。
forward_camera = None
try:
    from isaacsim.sensors.camera import Camera
    forward_camera = Camera(
        prim_path=BASE_PRIM + '/forward_camera',
        resolution=(64, 48),
        dt=0.1,
        translation=(0.45, 0.0, 0.04),
        orientation=(0.9848078, 0.0, 0.1736482, 0.0),
    )
    forward_camera.initialize(attach_rgb_annotator=False)
    # Camera 默认强制方形像素；这里按训练配置保留 64x48 + 90° 垂直 FOV。
    forward_camera.set_resolution((64, 48), maintain_square_pixels=False)
    # 注意：训练 TiledCamera 直接写 USD 属性 11.4 / 20.955 / 22.8；
    # isaacsim.sensors.camera 的 set_focal_length 会再乘 10，单位不一致。
    # 这里直接写 USD 属性，确保与训练相机完全同款。
    cprim = forward_camera.prim
    cprim.GetAttribute('focalLength').Set(11.4)
    cprim.GetAttribute('horizontalAperture').Set(20.955)
    cprim.GetAttribute('verticalAperture').Set(22.8)
    cprim.GetAttribute('clippingRange').Set(Gf.Vec2f(0.03, 2.5))
    forward_camera.attach_annotator('distance_to_image_plane')
    print('[camera] training-matched depth camera initialized at '
          '/World/go2/base/forward_camera (64x48, hFOV~85.2, vFOV~90)', flush=True)
    try:
        import os as _os
        if _os.environ.get('GO2_DEBUG_CAMERA'):
            cprim = forward_camera.prim
            xf = UsdGeom.Xformable(cprim).ComputeLocalToWorldTransform(0)
            o = xf.ExtractTranslation()
            f = xf.TransformDir(Gf.Vec3d(0, 0, -1))
            u = xf.TransformDir(Gf.Vec3d(0, 1, 0))
            print(f'[camera-debug] world_pos={tuple(round(v,3) for v in o)} '
                  f'forward(-Z)={tuple(round(v,3) for v in f)} '
                  f'up(+Y)={tuple(round(v,3) for v in u)}', flush=True)
            for a in ('focalLength','horizontalAperture','verticalAperture','clippingRange'):
                print(f'[camera-debug] {a}={cprim.GetAttribute(a).Get()}', flush=True)
    except Exception as e:
        print(f'[camera-debug] failed: {e}', flush=True)
except Exception as e:
    import traceback
    print(f'!! camera init failed: {type(e).__name__}: {e}', flush=True)
    traceback.print_exc()
    forward_camera = None

# ---------------- 物理频率：SimulationContext 运行时显式下发 ----------------
# 关键顺序：先建场景、后建 context（构造时接管当前 stage 并把 physics_dt/
# rendering_dt 全套设好；反过来会把 physics context 打废——runner 踩过）
from isaacsim.core.api import SimulationContext
sim_ctx = SimulationContext(physics_dt=SIM_DT, rendering_dt=SIM_DT)
print(f'SimulationContext: physics_dt={sim_ctx.get_physics_dt()} '
      f'({1.0 / sim_ctx.get_physics_dt():.0f}Hz), policy beat {1.0 / (sim_ctx.get_physics_dt() * DECIMATION):.0f}Hz',
      flush=True)

# ---------------- 建图（等价物：usda 的 ROS_Clock / ROS_JointStates / ROS_Imu） ----------------
# 接线完全镜像 usda（节点类型名一字不差，10-10 验证过的组合）
CTX = 'isaacsim.ros2.bridge.ROS2Context'
STEP = 'isaacsim.core.nodes.OnPhysicsStep'
SIMTIME = 'isaacsim.core.nodes.IsaacReadSimulationTime'


def _make_graph(path, nodes, connects, values):
    # pipeline_stage 必须在建图配置里传（Controller 会用 dict 键覆盖默认的
    # SIMULATION）：OnPhysicsStep 在节点创建瞬间检查宿主图，事后改 prim 属性
    # 虽也生效（实测 stamp 5ms）但每张图打一条 error；预先 DefinePrim 再 edit
    # 则 CreateGraphAsNode 包不住直接崩（graph_controller.py __create_graph）
    og.Controller.edit(
        {
            'graph_path': path,
            'evaluator_name': 'execution',
            'pipeline_stage': og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_ONDEMAND,
        },
        {
            og.Controller.Keys.CREATE_NODES: nodes,
            og.Controller.Keys.CONNECT: connects,
            og.Controller.Keys.SET_VALUES: values,
        },
    )


# 图 1：/clock（OnPhysicsStep → ReadSimTime → PublishClock）
_make_graph(
    '/World/Graph/ROS_Clock',
    [('Context', CTX), ('on_physics_step', STEP),
     ('ReadSimTime', SIMTIME), ('PublishClock', 'isaacsim.ros2.bridge.ROS2PublishClock')],
    [('Context.outputs:context', 'PublishClock.inputs:context'),
     ('on_physics_step.outputs:step', 'PublishClock.inputs:execIn'),
     ('ReadSimTime.outputs:simulationTime', 'PublishClock.inputs:timeStamp')],
    [('PublishClock.inputs:topicName', '/clock'),
     ('Context.inputs:useDomainIDEnvVar', True)],
)

# 图 2：/joint_states 发布 + /joint_command 订阅 → ArticulationController（200Hz 施加）
#   （= usda 的 ROS_JointStates 图；velocity/effort 通道不接——隐式位置驱动）
_make_graph(
    '/World/Graph/ROS_JointStates',
    [('Context', CTX), ('on_physics_step', STEP), ('ReadSimTime', SIMTIME),
     ('PublishJointState', 'isaacsim.ros2.bridge.ROS2PublishJointState'),
     ('SubscribeJointState', 'isaacsim.ros2.bridge.ROS2SubscribeJointState'),
     ('ArticulationController', 'isaacsim.core.nodes.IsaacArticulationController')],
    [('Context.outputs:context', 'PublishJointState.inputs:context'),
     ('Context.outputs:context', 'SubscribeJointState.inputs:context'),
     ('on_physics_step.outputs:step', 'PublishJointState.inputs:execIn'),
     ('on_physics_step.outputs:step', 'SubscribeJointState.inputs:execIn'),
     ('on_physics_step.outputs:step', 'ArticulationController.inputs:execIn'),
     ('ReadSimTime.outputs:simulationTime', 'PublishJointState.inputs:timeStamp'),
     ('SubscribeJointState.outputs:jointNames', 'ArticulationController.inputs:jointNames'),
     ('SubscribeJointState.outputs:positionCommand', 'ArticulationController.inputs:positionCommand')],
    [('PublishJointState.inputs:topicName', '/joint_states'),
     ('PublishJointState.inputs:targetPrim', BASE_PRIM),
     ('SubscribeJointState.inputs:topicName', '/joint_command'),
     ('ArticulationController.inputs:targetPrim', BASE_PRIM),
     ('Context.inputs:useDomainIDEnvVar', True)],
)

# 图 3：/imu（OnPhysicsStep → IsaacReadIMU → PublishImu）
_make_graph(
    '/World/Graph/ROS_Imu',
    [('Context', CTX), ('on_physics_step', STEP), ('ReadSimTime', SIMTIME),
     ('ReadIMU', 'isaacsim.sensors.physics.IsaacReadIMU'),
     ('PublishImu', 'isaacsim.ros2.bridge.ROS2PublishImu')],
    [('Context.outputs:context', 'PublishImu.inputs:context'),
     ('on_physics_step.outputs:step', 'ReadIMU.inputs:execIn'),
     ('ReadIMU.outputs:execOut', 'PublishImu.inputs:execIn'),
     ('ReadIMU.outputs:angVel', 'PublishImu.inputs:angularVelocity'),
     ('ReadIMU.outputs:linAcc', 'PublishImu.inputs:linearAcceleration'),
     ('ReadIMU.outputs:orientation', 'PublishImu.inputs:orientation'),
     ('ReadSimTime.outputs:simulationTime', 'PublishImu.inputs:timeStamp')],
    [('ReadIMU.inputs:imuPrim', BASE_PRIM + '/imu/Imu_Sensor'),
     ('PublishImu.inputs:topicName', '/imu'),
     ('Context.inputs:useDomainIDEnvVar', True)],
)

# 图 4（external/hybrid）：/odom —— launch 跑的 _copy.py 控制器是 odom 版
# （joint_states+odom 配对触发），没有这条图同步器永不触发、控制器静默不发
# /joint_command（2026-10-11 实踩；十一节"话题契约一致"漏了 odom，勘误）。
# inproc 模式不需要（obs 走 Fabric 真值）。接线与 usda 的 ROS_Odometry 逐字一致。
if args_cli.mode in ('external', 'hybrid'):
    _make_graph(
        '/World/Graph/ROS_Odometry',
        [('Context', CTX), ('on_physics_step', STEP), ('ReadSimTime', SIMTIME),
         ('ComputeOdometry', 'isaacsim.core.nodes.IsaacComputeOdometry'),
         ('PublishOdometry', 'isaacsim.ros2.bridge.ROS2PublishOdometry')],
        [('Context.outputs:context', 'PublishOdometry.inputs:context'),
         ('on_physics_step.outputs:step', 'ComputeOdometry.inputs:execIn'),
         ('ComputeOdometry.outputs:execOut', 'PublishOdometry.inputs:execIn'),
         ('ReadSimTime.outputs:simulationTime', 'PublishOdometry.inputs:timeStamp'),
         ('ComputeOdometry.outputs:angularVelocity', 'PublishOdometry.inputs:angularVelocity'),
         ('ComputeOdometry.outputs:globalLinearVelocity', 'PublishOdometry.inputs:linearVelocity'),
         ('ComputeOdometry.outputs:orientation', 'PublishOdometry.inputs:orientation'),
         ('ComputeOdometry.outputs:position', 'PublishOdometry.inputs:position')],
        [('PublishOdometry.inputs:topicName', '/odom'),
         ('ComputeOdometry.inputs:chassisPrim', BASE_PRIM),
         ('PublishOdometry.inputs:publishRawVelocities', False),
         ('Context.inputs:useDomainIDEnvVar', True)],
    )

# 图 5（仅 inproc）：/cmd_vel 订阅 —— 进程内策略每拍读输出属性取速度指令。
# external 模式下控制器自己订 /cmd_vel，无需此图。
if args_cli.mode == 'inproc':
    _make_graph(
        '/World/Graph/ROS_CmdVel',
        [('Context', CTX), ('on_physics_step', STEP),
         ('SubscribeTwist', 'isaacsim.ros2.bridge.ROS2SubscribeTwist')],
        [('Context.outputs:context', 'SubscribeTwist.inputs:context'),
         ('on_physics_step.outputs:step', 'SubscribeTwist.inputs:execIn')],
        [('SubscribeTwist.inputs:topicName', '/cmd_vel'),
         ('Context.inputs:useDomainIDEnvVar', True)],
    )
simulation_app.update()
print(f'graphs built: {len(og.get_all_graphs())} (expect 4)', flush=True)

# ---------------- 蹲姿初始化（play → 暂停 → 摆关节+钉目标 → 恢复） ----------------
# 直腿位形下自碰撞重叠会被 PhysX 弹飞；驱动目标也要钉蹲姿，否则隐式 PD 会在
# 首条 ROS 命令（DDS 往返 10-30ms）到达前把腿拽直（runner 验证过的顺序）
timeline = omni.timeline.get_timeline_interface()
timeline.play()
settings = carb.settings.get_settings()
settings.set_bool('/physics/paused', True)
simulation_app.update()
art = None
try:
    enable_extension('isaacsim.core.prims')
    simulation_app.update()
    from isaacsim.core.prims.impl.articulation import Articulation
    art = Articulation(BASE_PRIM)
    art.initialize()
    names = list(art.dof_names)
    pos = np.zeros(len(names))
    for i, n in enumerate(names):
        for key, v in CROUCH.items():
            if key in n:
                pos[i] = v
    art.set_joint_positions(pos)
    art.set_joint_velocities(np.zeros(len(names)))
    art.set_joint_position_targets(pos)
    # 出生高度自检：组合后世界变换的 z（暂停态，值即出生位）；失败则退回
    # authored xformOp:translate（本地层意见组合必胜）
    try:
        m = UsdGeom.XformCache().ComputeLocalToWorldTransform(
            stage.GetPrimAtPath(BASE_PRIM))
        base_z = m[3][2]
    except Exception as e:
        t = stage.GetPrimAtPath(ROBOT_PRIM).GetAttribute('xformOp:translate').Get()
        base_z = t[2] if t else float('nan')
        print(f'(XformCache failed: {type(e).__name__}: {e}; using authored translate)', flush=True)
    print(f'joints initialized to crouch (targets too): {len(names)} dof, '
          f'base world z={base_z:.3f} (expect ~{SPAWN_Z})', flush=True)
except Exception as e:
    print(f'joint init FAILED (falling back to straight legs): {e}', flush=True)
finally:
    settings.set_bool('/physics/paused', False)

# ---------------- hybrid 守门：等控制器就绪再放物理 ----------------
# 若放任先跑：PD-hold 蹲姿会缓沉 ~12cm（固定蹲姿目标非平衡位形，tau≈10.8Nm
# 平衡），控制器后上线就把沉没位捕获成 odom 原点 → obs[16] 被钉死 0.4（五-2
# 坑，2026-10-11 实测）。守门信号用 /go2_controller_ready（控制器策略加载完
# 的 liveness 话题，数据无关 → 暂停物理无死锁；exec 脚本方案A 同款）。
if args_cli.mode == 'hybrid':
    # 固定 25s 墙钟宽限（而非 DDS 轮询：ros2 CLI 在 kit 进程内必崩，且 180s 长暂停
    # + 泵 update 会把 articulation view 弄失效=关节锁死雕像，2026-10-11 实测两次）。
    # 用法约定：先起控制器（策略加载 ~15-20s）再起本脚本；25s 内控制器上线则首条
    # odom 原点≈出生位，obs 无 +12cm 钉死偏置。
    settings.set_bool('/physics/paused', True)
    print('[hybrid] physics paused for 25s controller grace window '
          '(launch the controller NOW)', flush=True)
    _t0w = time.time()
    while time.time() - _t0w < 5.0:
        simulation_app.update()
    settings.set_bool('/physics/paused', False)
    print('[hybrid] grace window over — unpausing', flush=True)


# ---------------- 进程内策略（--mode inproc，十三节终极方案） ----------------
# 闭环 obs(真值) → policy(50Hz, GRU hidden_state 跨拍) → DCMotor τ(每物理步
# 200Hz 用最新 q,q̇ 重算) → set_joint_efforts，全在本进程。与 play.py 的
# decimation 语义逐拍对齐：manager_based_env.step 的 apply_action 在 decimation
# 循环内 → q* 拍内保持 4 步、τ 每子步以当时关节状态重算（articulation.py
# write_data_to_sim → actuator.compute(joint_pos, joint_vel) 实证）。
class _InprocPolicy:
    """进程内：61 维 proprio + 64×48 depth → VisualGRUStudent → DCMotor τ。

    观测顺序与训练 student 组一致（已删除 base_root_pos）：
      [0:3]   base_lin_vel (body frame, m/s, no scale)
      [3:6]   base_ang_vel * 0.2
      [6:9]   projected_gravity
      [9:12]  velocity_commands (body-frame command)
      [12]    base_height (world z, m)
      [13:25] joint_pos_rel (rad)
      [25:37] joint_vel_rel * 0.05
      [37:49] joint_effort * 0.01
      [49:61] last_action (previous policy output)
    """

    def __init__(self, articulation, policy_path, camera=None,
                 cmd_vx=0.6, cmd_vy=0.0, cmd_wz=0.0, height_cmd=0.35,
                 cmd_source='fixed', dump_depth=False, origin_x=1.0, origin_y=0.0):
        import torch
        self.torch = torch
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        VisualGRUStudent = _load_visual_student_class()
        student = VisualGRUStudent(proprio_dim=61, depth_shape=(1, 48, 64), action_dim=12)
        ckpt = torch.load(policy_path, map_location='cpu', weights_only=False)
        state = ckpt.get('model_state_dict', ckpt)
        student.load_state_dict(state)
        student = student.to(self.device).eval()
        student.reset()
        self.student = student
        self.camera = camera
        self.cmd_source = cmd_source
        self.dump_depth = dump_depth
        self._depth_dumped = False
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.fixed_cmd = np.array([cmd_vx, cmd_vy, cmd_wz], dtype=np.float32)
        self.cmd = self.fixed_cmd.copy()
        self.height_cmd = height_cmd  # kept for old logs, not part of 61-dim obs

        self.art = articulation
        # 三组常量与 bridge 控制器 / 训练 unitree.py 同源
        self.default_pos = np.array([0.0] * 4 + [0.8] * 4 + [-1.5] * 4)
        self.action_scale = np.array([0.125] * 4 + [0.25] * 4 + [0.25] * 4)
        self.kp, self.kd = 25.0, 0.5
        self.effort_limit = 23.5
        self.saturation_effort = 23.5
        self.vel_limit = 30.0
        self.vel_at_effort_lim = self.vel_limit * (1 + self.effort_limit / self.saturation_effort)

        self.obs = np.zeros(61)
        self.action = np.zeros(12)
        self.q_star = self.default_pos.copy()
        self.tau = np.zeros(12)
        self.ticks = 0
        self._gate_ok = True
        self._infer_err = False
        self.depth = np.zeros((1, 1, 48, 64), dtype=np.float32)
        self.depth_valid = False

        self.obs_fh = open('/tmp/go2_obs_inproc.csv', 'w')
        self.obs_fh.write('t,' + ','.join(f'o{i}' for i in range(61)) + '\n')
        self.act_fh = open('/tmp/go2_act_inproc.csv', 'w')
        self.act_fh.write('t,' + ','.join(f'a{i}' for i in range(12)) + '\n')
        print(f'[inproc] visual student loaded: {policy_path} '
              f'device={self.device}; cmd={self.cmd.tolist()}; '
              f'height_cmd(ignored_by_student)={height_cmd}; '
              f'camera={"yes" if camera is not None else "NO"}', flush=True)

        _names = list(self.art.dof_names)
        _kinds = [n.split('_')[1] if '_' in n else n for n in _names]
        print(f'[inproc] dof order: {_names}', flush=True)
        if _kinds != ['hip'] * 4 + ['thigh'] * 4 + ['calf'] * 4:
            print(f'!! WARNING: dof 序与训练 hip x4/thigh x4/calf x4 不符: {_names}', flush=True)

    def _read_depth(self):
        if self.camera is None:
            return
        try:
            frame = self.camera.get_current_frame()
            d = frame.get('distance_to_image_plane') if frame else None
            if d is None:
                return
            d = np.asarray(d, dtype=np.float32).squeeze()
            if d.shape != (48, 64):
                return
            d = np.nan_to_num(d, nan=2.5, posinf=2.5, neginf=0.0)
            self.depth[0, 0] = 1.0 - np.clip(d / 2.5, 0.0, 1.0)
            self.depth_valid = True
            if self.dump_depth and not self._depth_dumped:
                np.save('/tmp/deploy_depth.npy', self.depth[0, 0])
                np.save('/tmp/deploy_depth_raw.npy', d)
                self._depth_dumped = True
                print(f'[depth] dumped /tmp/deploy_depth.npy raw min={float(d.min()):.3f} max={float(d.max()):.3f} mean={float(d.mean()):.3f}', flush=True)
        except Exception:
            pass

    def _compute_obs(self):
        pos, quat = self.art.get_world_poses(usd=False)
        p = np.asarray(pos[0], dtype=np.float64)
        R = self.quat_to_rot_matrix(np.asarray(quat[0], dtype=np.float64))
        vel = np.asarray(self.art.get_velocities()[0], dtype=np.float64)
        q = np.asarray(self.art.get_joint_positions()[0], dtype=np.float64)
        qd = np.asarray(self.art.get_joint_velocities()[0], dtype=np.float64)
        if self.cmd_source == 'ros':
            self.cmd = self.read_cmd_vel()
        elif args_cli.yaw_mode == 'rate':
            self.cmd = self.fixed_cmd.copy()
        else:
            # 训练命令生成器 heading_command=True：wz = clip(k*(target_yaw-yaw), ±0.5)
            # 部署固定直行同样加入 heading hold，避免开环 yaw 漂移。
            yaw = math.atan2(R[1, 0], R[0, 0])
            wz = float(np.clip((0.0 - yaw) * 1.0, -0.5, 0.5))
            self.cmd = np.array([self.fixed_cmd[0], self.fixed_cmd[1], wz], dtype=np.float32)
        self._read_depth()
        o = self.obs
        o[0:3] = R.T @ vel[0:3]                       # base_lin_vel
        o[3:6] = (R.T @ vel[3:6]) * 0.2               # base_ang_vel * 0.2
        o[6:9] = R.T @ np.array([0.0, 0.0, -1.0])     # projected_gravity
        o[9:12] = self.cmd                            # velocity_commands
        o[12] = p[2]                                  # base_height
        o[13:25] = q - self.default_pos               # joint_pos_rel
        o[25:37] = qd * 0.05                          # joint_vel_rel * 0.05
        o[37:49] = self.tau * 0.01                    # joint_effort * 0.01
        o[49:61] = self.action                        # last_action
        return o

    def read_cmd_vel(self):
        """从图 5（ROS_CmdVel）输出属性读 /cmd_vel（图 200Hz 拉新，这里 50Hz 读缓存值）。

        ROS 未起/图缺失时返回零指令 —— 静站测试不依赖任何 ROS 端。"""
        try:
            lin = np.asarray(og.Controller.get(
                '/World/Graph/ROS_CmdVel/SubscribeTwist.outputs:linearVelocity')).flatten()
            ang = np.asarray(og.Controller.get(
                '/World/Graph/ROS_CmdVel/SubscribeTwist.outputs:angularVelocity')).flatten()
            return float(lin[0]), float(lin[1]), float(ang[2])
        except Exception:
            return 0.0, 0.0, 0.0

    def _dc_motor_torque(self, q_star, pos, vel):
        tau_pd = self.kp * (q_star - pos) + self.kd * (0.0 - vel)
        vc = np.clip(vel, -self.vel_at_effort_lim, self.vel_at_effort_lim)
        top = np.minimum(self.saturation_effort * (1.0 - vc / self.vel_limit), self.effort_limit)
        bottom = np.maximum(self.saturation_effort * (-1.0 - vc / self.vel_limit), -self.effort_limit)
        return np.clip(tau_pd, bottom, top)

    def _policy_beat(self, t_sim):
        o = self._compute_obs()
        self.obs_fh.write(f'{t_sim:.4f},' + ','.join(f'{v:.6f}' for v in o) + '\n')

        if not self.depth_valid:
            self.action[:] = 0.0
            o[49:61] = 0.0
            self._infer_err = True
        elif not (0.10 < o[12] < 0.70):
            self.student.reset()
            self.action[:] = 0.0
            o[49:61] = 0.0
            if self._gate_ok:
                print(f'[inproc] obs sanity gate TRIPPED: base_height={o[12]:.3f} '
                      f'(zero action + GRU reset)', flush=True)
            self._gate_ok = False
        else:
            self._gate_ok = True
            try:
                with self.torch.no_grad():
                    p = self.torch.from_numpy(o).view(1, -1).float().to(self.device)
                    d = self.torch.from_numpy(self.depth).float().to(self.device)
                    act = self.student.act_inference(p, d)
                    self.action[:] = act.detach().view(-1).cpu().numpy()
                self._infer_err = False
            except Exception as e:
                self.action[:] = 0.0
                if not self._infer_err:
                    print(f'[inproc] !! visual inference failed: {e} -> zero action', flush=True)
                self._infer_err = True

        self.act_fh.write(f'{t_sim:.4f},' + ','.join(f'{v:.6f}' for v in self.action) + '\n')
        self.q_star = self.default_pos + self.action * self.action_scale
        self.ticks += 1
        if self.ticks % 100 == 0:
            self.obs_fh.flush()
            self.act_fh.flush()
            try:
                _wp, _ = self.art.get_world_poses(usd=False)
                _x = float(_wp[0][0])
            except Exception:
                _x = float('nan')
            print(f'[inproc] t={t_sim:6.1f}s x={_x:6.2f} z={o[12]:.3f} '
                  f'max|qd|={np.max(np.abs(o[25:37])) / 0.05:5.1f}rad/s '
                  f'mean|a|={np.mean(np.abs(self.action)):5.2f} '
                  f'max|tau|={np.max(np.abs(self.tau)):5.1f}Nm depth={self.depth_valid}', flush=True)

    def tick(self, step):
        if step % DECIMATION == 0:
            self._policy_beat(step * SIM_DT)
        q = np.asarray(self.art.get_joint_positions()[0], dtype=np.float64)
        qd = np.asarray(self.art.get_joint_velocities()[0], dtype=np.float64)
        self.tau = self._dc_motor_torque(self.q_star, q, qd)
        self.art.set_joint_efforts(self.tau.reshape(1, -1))

    def close(self):
        self.obs_fh.flush()
        self.act_fh.flush()
        self.obs_fh.close()
        self.act_fh.close()

    @staticmethod
    def quat_to_rot_matrix(quat):
        q = np.array(quat, dtype=np.float64, copy=True)
        nq = np.dot(q, q)
        if nq < 1e-10:
            return np.identity(3)
        q *= np.sqrt(2.0 / nq)
        q = np.outer(q, q)
        return np.array(
            (
                (1.0 - q[2, 2] - q[3, 3], q[1, 2] - q[3, 0], q[1, 3] + q[2, 0]),
                (q[1, 2] + q[3, 0], 1.0 - q[1, 1] - q[3, 3], q[2, 3] - q[1, 0]),
                (q[1, 3] - q[2, 0], q[2, 3] + q[1, 0], 1.0 - q[1, 1] - q[2, 2]),
            ),
            dtype=np.float64,
        )


class _ExplicitEffortApplier:
    """hybrid 模式：指令外部发、力矩进程内显式（2026-10-11）。

    外部控制器经 /joint_command 发 q*（setpoint 语义，容忍 DDS 延迟——按
    "setpoint 接口容忍延迟、feedback 接口不容忍"的判决结论设计）；本进程每个
    物理步从 ROS_JointStates 图的订阅节点读最新目标缓存、用当拍 (q,q̇) 重算
    DCMotor τ 并 set_joint_efforts —— 力矩环零延迟，actuation 与 inproc/play
    完全同构。控制器上线前用出生蹲姿目标显式 hold（无方案A的无人着力塌落窗口）。
    """

    def __init__(self, articulation):
        self.art = articulation
        # DCMotor 参数与 _InprocPolicy / 控制器同源（训练 unitree.py 标称）
        self.kp, self.kd = 25.0, 0.5
        self.effort_limit = 23.5
        self.saturation_effort = 23.5
        self.vel_limit = 30.0
        self.vel_at_effort_lim = self.vel_limit * (1 + self.effort_limit / self.saturation_effort)  # 60.0
        self.default_pos = np.array([0.0] * 4 + [0.8] * 4 + [-1.5] * 4)
        self.q_star = self.default_pos.copy()   # 上线前 hold 蹲姿
        self._names_map = None                  # 消息关节名 -> dof 序（首条消息懒建）
        self._ext_cmd = False                   # 是否已收到外部 q*
        self.steps = 0
        self.tau = np.zeros(12)
        # 句柄式读取（字符串路径 og.Controller.get 对本图节点会永久 lookup 失败，
        # 2026-10-11 实测；改为一次性解析 node/attr 句柄、逐拍 attr.get()。
        # 该版本 Node 无 get_name，用 get_prim_path 尾段匹配）
        try:
            g = og.get_graph_by_path('/World/Graph/ROS_JointStates')
            _paths = []
            for n in g.get_nodes():
                try:
                    _paths.append(str(n.get_prim_path()))
                except Exception:
                    _paths.append(f'<{type(n).__name__}:no-path:{sorted(a for a in dir(n) if "prim" in a.lower() or "path" in a.lower())}>')
            if not any(p.endswith('/SubscribeJointState') for p in _paths):
                print(f'[hybrid] graph nodes: {_paths}', flush=True)
            sub = next(n for n in g.get_nodes()
                       if str(n.get_prim_path()).endswith('/SubscribeJointState'))
            self._pos_attr = sub.get_attribute('outputs:positionCommand')
            self._names_attr = sub.get_attribute('outputs:jointNames')
            print('[hybrid] subscriber attr handles resolved', flush=True)
        except Exception as e:
            self._pos_attr = self._names_attr = None
            print(f'[hybrid] !! attr handle resolve failed: {type(e).__name__}: {e}', flush=True)

    def _read_q_star(self):
        """从 ROS_JointStates 图订阅节点读最新 /joint_command 位置目标缓存。

        图 200Hz 拉新，这里每物理步读缓存即可；无消息/图未就绪时保持当前 q*。"""
        if self._pos_attr is None:
            return
        try:
            names = self._names_attr.get()
            pos = np.asarray(self._pos_attr.get()).flatten()
            if names is None or len(names) == 0 or pos.size != len(names):
                return
            if self._names_map is None:
                dof = list(self.art.dof_names)
                self._names_map = {str(n): dof.index(str(n)) for n in names if str(n) in dof}
            for i, n in enumerate(names):
                j = self._names_map.get(str(n))
                if j is not None:
                    self.q_star[j] = pos[i]
            if not self._ext_cmd:
                self._ext_cmd = True
                print('[hybrid] external q* received — controller online, '
                      'torque now tracks /joint_command', flush=True)
        except Exception as e:
            if self.steps < 4:
                print(f'[hybrid] read_q_star early EXC: {type(e).__name__}: {e}', flush=True)

    def _dc_motor_torque(self, q_star, pos, vel):
        # 与 _InprocPolicy._dc_motor_torque / isaaclab actuator_pd.py 逐行同构
        tau_pd = self.kp * (q_star - pos) + self.kd * (0.0 - vel)
        vc = np.clip(vel, -self.vel_at_effort_lim, self.vel_at_effort_lim)
        top = np.minimum(self.saturation_effort * (1.0 - vc / self.vel_limit), self.effort_limit)
        bottom = np.maximum(self.saturation_effort * (-1.0 - vc / self.vel_limit), -self.effort_limit)
        return np.clip(tau_pd, bottom, top)

    def tick(self, step):
        self._read_q_star()
        q = np.asarray(self.art.get_joint_positions()[0], dtype=np.float64)
        qd = np.asarray(self.art.get_joint_velocities()[0], dtype=np.float64)
        self.tau = self._dc_motor_torque(self.q_star, q, qd)
        self.art.set_joint_efforts(self.tau.reshape(1, -1))
        self.steps += 1
        if self.steps % 400 == 0:   # 每 2s 仿真打一行状态（z_true=物理真值，对照 /odom）
            try:
                wp, _ = self.art.get_world_poses(usd=False)
                zt = wp[0][2]
            except Exception:
                zt = float('nan')
            print(f'[hybrid] t={step * SIM_DT:6.1f}s z_true={zt:.3f} ext_cmd={int(self._ext_cmd)} '
                  f'max|tau|={np.max(np.abs(self.tau)):5.1f}Nm', flush=True)

    def close(self):
        pass


inproc = None
if args_cli.mode == 'inproc':
    if art is None:
        raise SystemExit('!! inproc 模式要求 articulation 初始化成功（蹲姿块失败），先排查上方错误')
    inproc = _InprocPolicy(art, args_cli.policy, forward_camera, args_cli.cmd_vx, args_cli.cmd_vy, args_cli.cmd_wz, args_cli.height_cmd, args_cli.cmd_source, args_cli.dump_depth, args_cli.origin_x, args_cli.origin_y)
elif args_cli.mode == 'hybrid':
    if art is None:
        raise SystemExit('!! hybrid 模式要求 articulation 初始化成功（蹲姿块失败），先排查上方错误')
    inproc = _ExplicitEffortApplier(art)
    print('[hybrid] drive 0/0/1e9; holding crouch via explicit torque until controller online', flush=True)

# 对齐训练 reset：根位姿/关节姿态/速度全部复位到训练初始状态。
if art is not None:
    try:
        art.set_world_poses(positions=np.array([[SPAWN_X, 0.0, SPAWN_Z]], dtype=np.float64),
                            orientations=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64))
        _names = list(art.dof_names)
        _pos = np.zeros(len(_names), dtype=np.float64)
        for _i, _n in enumerate(_names):
            for _k, _v in CROUCH.items():
                if _k in _n:
                    _pos[_i] = _v
        art.set_joint_positions(_pos)
        art.set_joint_velocities(np.zeros(len(_names), dtype=np.float64))
        art.set_joint_position_targets(_pos)
        art.set_velocities(np.zeros((1, 6), dtype=np.float64))
        print('[inproc] initial root/joint state reset to training spawn (match training reset)', flush=True)
    except Exception as e:
        print(f'[inproc] !! initial state reset failed: {e}', flush=True)
 
# ---------------- 主循环：直接步物理（每步 5ms → 图 200Hz → 策略拍 50Hz） ----------------
physics = sim_ctx._physics_context
total_steps = int(args_cli.seconds / SIM_DT)
t0 = time.time()
step = 0
while step < total_steps:
    if timeline.is_stopped():
        print('timeline stopped (GUI stop button); exiting run loop', flush=True)
        break
    if not timeline.is_playing():
        simulation_app.update()
        time.sleep(0.05)
        continue
    if inproc is not None:
        # inproc：step%DECIMATION==0 处为策略拍（50Hz），每个物理步施加 DCMotor τ
        # hybrid：每物理步读外部 q* 缓存 → DCMotor τ → 施加（先写力矩再步物理
        #         = play 的 write_data_to_sim → sim.step）
        inproc.tick(step)
    physics._step(current_time=sim_ctx.current_time)
    step += 1
    if args_cli.gui and step % args_cli.render_every == 0:
        simulation_app.update()
    elif forward_camera is not None and step % 20 == 0:
        # 10Hz camera update for visual student even in headless deployment.
        simulation_app.update()
    if step % 4000 == 0:
        sim_t = step * SIM_DT
        print(f'~{step} physics steps, sim {sim_t:.1f}s, wall {time.time() - t0:.0f}s '
              f'({sim_t / (time.time() - t0):.2f}x RT)', flush=True)

print(f'run loop finished: {step} steps = {step * SIM_DT:.1f}s sim, '
      f'wall {time.time() - t0:.0f}s — NORMAL exit (increase --seconds to run longer)',
      flush=True)
if inproc is not None:
    inproc.close()
timeline.stop()
simulation_app.close()
print('done', flush=True)
