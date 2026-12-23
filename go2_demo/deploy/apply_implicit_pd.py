"""切回隐式位置驱动(增益25/0.5, maxForce23.5)并断开 effortCommand 接线。
组合: 隐式位置模式 + 蹲姿初始化 + 摩擦材质 + 本地力矩观测重构 + action clip。
"""
EXT = '/root/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311'
import sys
sys.path.insert(0, EXT)
from pxr import Usd, Sdf

SCENE = '/workspace/go2_demo/deploy/go2_ros_tutorial.usda'
stage = Usd.Stage.Open(SCENE)

def set_attr(prim, name, value):
    a = prim.GetAttribute(name)
    if not a.IsValid():
        t = {float: Sdf.ValueTypeNames.Float}[type(value)]
        a = prim.CreateAttribute(name, t, True)
    a.Set(value)

n = 0
for leg in ('FL', 'FR', 'RL', 'RR'):
    for part in ('hip', 'thigh', 'calf'):
        p = stage.GetPrimAtPath(f'/World/go2/joints/{leg}_{part}_joint')
        assert p.IsValid()
        set_attr(p, 'drive:angular:physics:stiffness', 25.0)
        set_attr(p, 'drive:angular:physics:damping', 0.5)
        set_attr(p, 'drive:angular:physics:maxForce', 23.5)
        n += 1
print(f'恢复隐式 PD 25/0.5/23.5: {n}/12')

# 断开 effortCommand 接线
ctrl = stage.GetPrimAtPath('/World/Graph/ROS_JointStates/ArticulationController')
attr = ctrl.GetAttribute('inputs:effortCommand')
if attr.IsValid():
    attr.ClearConnections()
    print('effortCommand 接线已断开')

stage.GetRootLayer().Save()
print('saved')
