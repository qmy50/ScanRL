"""方案 A 场景侧: 显式力矩模式 (复刻 Isaac Lab explicit actuator 初始化)。"""
EXT = '/root/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311'
import sys
sys.path.insert(0, EXT)
from pxr import Usd, Sdf

SCENE = '/workspace/go2_demo/deploy/go2_ros_tutorial.usda'
stage = Usd.Stage.Open(SCENE)

def set_attr(prim, name, value):
    a = prim.GetAttribute(name)
    if not a.IsValid():
        t = {float: Sdf.ValueTypeNames.Float, int: Sdf.ValueTypeNames.Int}[type(value)]
        a = prim.CreateAttribute(name, t, True)
    a.Set(value)

# 1+2. 12 个关节: 增益清零 + maxForce 1e9
n = 0
for leg in ('FL', 'FR', 'RL', 'RR'):
    for part in ('hip', 'thigh', 'calf'):
        p = stage.GetPrimAtPath(f'/World/go2/joints/{leg}_{part}_joint')
        assert p.IsValid()
        set_attr(p, 'drive:angular:physics:stiffness', 0.0)
        set_attr(p, 'drive:angular:physics:damping', 0.0)
        set_attr(p, 'drive:angular:physics:maxForce', 1.0e9)
        n += 1
print(f'关节增益清零+maxForce 1e9: {n}/12')

# 3. 图接线: SubscriberJointState.effortCommand → ArticulationController.effortCommand
ctrl = stage.GetPrimAtPath('/World/Graph/ROS_JointStates/ArticulationController')
attr = ctrl.GetAttribute('inputs:effortCommand')
if not attr.IsValid():
    attr = ctrl.CreateAttribute('inputs:effortCommand', Sdf.ValueTypeNames.DoubleArray, True)
attr.SetConnections([Sdf.Path('/World/Graph/ROS_JointStates/SubscriberJointState.outputs:effortCommand')])
print('effortCommand 接线完成')

stage.GetRootLayer().Save()
print('saved')
