"""方案 B（pxr API 版）：训练场景物理对齐，兼容 Kit 重序列化过的文件。"""
EXT = '/root/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311'
import sys
sys.path.insert(0, EXT)
from pxr import Usd, UsdPhysics, Sdf

SCENE = '/workspace/go2_demo/deploy/go2_ros_tutorial.usda'
stage = Usd.Stage.Open(SCENE)

TYPEMAP = {float: Sdf.ValueTypeNames.Float, int: Sdf.ValueTypeNames.Int,
           bool: Sdf.ValueTypeNames.Bool, str: Sdf.ValueTypeNames.String}

def set_attr(prim, name, value):
    a = prim.GetAttribute(name)
    if not a.IsValid():
        a = prim.CreateAttribute(name, TYPEMAP[type(value)], True)
    a.Set(value)

# ---------- 1. articulation 根: 自碰撞 + 求解器迭代 (训练 articulation_props) ----------
base = stage.GetPrimAtPath('/World/go2/base')
assert base.IsValid()
set_attr(base, 'physxArticulation:enabledSelfCollisions', True)
set_attr(base, 'physxArticulation:solverPositionIterationCount', 4)
set_attr(base, 'physxArticulation:solverVelocityIterationCount', 0)
print('base articulation: OK')

# ---------- 2. 所有刚体: depenetration/damping/限速 (训练 rigid_props) ----------
bodies = ['base'] + [f'{leg}_{part}' for leg in ('FL','FR','RL','RR')
                     for part in ('hip','thigh','calf','foot')] + ['Head_upper','Head_lower']
n = 0
for b in bodies:
    p = stage.GetPrimAtPath(f'/World/go2/{b}')
    if not p.IsValid():
        print('  缺 body:', b); continue
    # 离线 pxr 无 PhysX schema 插件，直接写 apiSchemas 元数据（等效 ApplyAPI）
    if not p.HasAPI('PhysxSchemaPhysxRigidBodyAPI'):
        op = p.GetMetadata('apiSchemas') or Sdf.TokenListOp()
        op.prependedItems = list(op.prependedItems or []) + ['PhysxSchemaPhysxRigidBodyAPI']
        p.SetMetadata('apiSchemas', op)
    set_attr(p, 'physxRigidBody:maxDepenetrationVelocity', 1.0)
    set_attr(p, 'physxRigidBody:maxLinearVelocity', 1000.0)
    set_attr(p, 'physxRigidBody:maxAngularVelocity', 1000.0)
    n += 1
print(f'bodies: {n}/19')

# ---------- 3. 关节: 速度上限 + 目标/初始姿态=默认蹲姿 ----------
DEFAULT = {'hip': 0.0, 'thigh': 0.8, 'calf': -1.5}
n = 0
for leg in ('FL','FR','RL','RR'):
    for part in ('hip','thigh','calf'):
        j = f'{leg}_{part}_joint'
        p = stage.GetPrimAtPath(f'/World/go2/joints/{j}')
        assert p.IsValid(), j
        q0 = DEFAULT[part]
        set_attr(p, 'drive:angular:physics:maxJointVelocity', 30.0)
        set_attr(p, 'drive:angular:physics:targetPosition', q0)
        set_attr(p, 'drive:angular:physics:targetVelocity', 0.0)
        set_attr(p, 'state:angular:physics:position', q0)
        n += 1
print(f'joints: {n}/12')

# ---------- 4. PhysicsScene: Isaac Lab 训练默认 PhysX 参数 ----------
scene = stage.GetPrimAtPath('/World/PhysicsScene')
for k, v in [('physxScene:enableGPUDynamics', True),
             ('physxScene:enableStabilization', True),
             ('physxScene:enableCCD', False),
             ('physxScene:solverType', 'TGS'),
             ('physxScene:bounceThresholdVelocity', 0.5),
             ('physxScene:frictionOffsetThreshold', 0.04),
             ('physxScene:frictionCorrelationDistance', 0.025)]:
    set_attr(scene, k, v)
print('PhysicsScene: OK')

# ---------- 5. 出生高度归位训练值 0.38 ----------
robot = stage.GetPrimAtPath('/World/go2')
xt = robot.GetAttribute('xformOp:translate')
xt.Set((0.0, 0.0, 0.38))
print('go2 z → 0.38')

stage.GetRootLayer().Save()
print('saved')
