"""修复1b: 给 /World/go2/colliders/** 27个碰撞体绑定 RobotMaterial(离线写 over)。"""
EXT = '/root/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311'
import sys
sys.path.insert(0, EXT)
from pxr import Usd, Sdf

SCENE = '/workspace/go2_demo/deploy/go2_ros_tutorial.usda'
stage = Usd.Stage.Open(SCENE)

SHAPES = ['base/mesh_0/box'] + [f'{leg}_{part}/{mesh}' for leg in ('FL','FR','RL','RR')
        for part, mesh in [('hip','mesh_0/cylinder'), ('thigh','mesh_0/box'),
                           ('calf','mesh_0/cylinder'), ('calf','mesh_1/cylinder'),
                           ('calf','mesh_2/cylinder'), ('foot','mesh_0/sphere')]] \
        + ['Head_upper/mesh_0/cylinder', 'Head_lower/mesh_0/sphere']

n = 0
for rel_path in SHAPES:
    p = stage.OverridePrim(f'/World/go2/colliders/{rel_path}')
    r = p.GetRelationship('material:binding:physics')
    if not r:
        r = p.CreateRelationship('material:binding:physics')
    r.SetTargets([Sdf.Path('/World/RobotMaterial')])
    n += 1
print(f'绑定 {n} 个碰撞体')
stage.GetRootLayer().Save()
print('saved')
