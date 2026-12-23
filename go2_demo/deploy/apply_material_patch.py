"""修复1: 场景加机器人摩擦材质(对齐训练 robot spawn material 1.0/1.0/multiply)。"""
EXT = '/root/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311'
import sys
sys.path.insert(0, EXT)
from pxr import Usd, Sdf

SCENE = '/workspace/go2_demo/deploy/go2_ros_tutorial.usda'
stage = Usd.Stage.Open(SCENE)

# 机器人碰撞材质（训练 scene.robot.spawn.physics_material: 1.0/1.0/multiply）
robot_mat = stage.DefinePrim('/World/RobotMaterial', 'PhysicsMaterial')
robot_mat.CreateAttribute('physics:staticFriction', Sdf.ValueTypeNames.Float).Set(1.0)
robot_mat.CreateAttribute('physics:dynamicFriction', Sdf.ValueTypeNames.Float).Set(1.0)
robot_mat.CreateAttribute('physics:restitution', Sdf.ValueTypeNames.Float).Set(0.0)
robot_mat.CreateAttribute('physics:frictionCombineMode', Sdf.ValueTypeNames.Token).Set('multiply')
robot_mat.CreateAttribute('physics:restitutionCombineMode', Sdf.ValueTypeNames.Token).Set('multiply')

# 地面材质补 combine mode（训练地形材质同款）
ground = stage.GetPrimAtPath('/World/GroundMaterial')
for a, v in [('physics:frictionCombineMode', 'multiply'), ('physics:restitutionCombineMode', 'multiply')]:
    at = ground.GetAttribute(a)
    if not at.IsValid():
        at = ground.CreateAttribute(a, Sdf.ValueTypeNames.Token)
    at.Set(v)

stage.GetRootLayer().Save()
print('材质已写入: /World/RobotMaterial + Ground combine mode')
