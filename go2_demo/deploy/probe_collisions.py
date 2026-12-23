"""探查 go2 碰撞体的真实结构。"""
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": True})
import omni.usd
from pxr import Usd, UsdPhysics
from isaacsim.core.utils.extensions import enable_extension
enable_extension("omni.graph.bundle.action")
simulation_app.update()

ctx = omni.usd.get_context()
ctx.open_stage("/workspace/go2_demo/deploy/go2_ros_tutorial.usda")
simulation_app.update()
stage = ctx.get_stage()

def dump(prim, depth=0, maxdepth=4):
    ps = prim.GetPath().pathString
    apis = prim.GetMetadata('apiSchemas')
    apis_s = str(apis.prependedItems) if apis else ''
    print('  ' * depth + f"{ps.split('/')[-1]} <{prim.GetTypeName()}> {apis_s}")
    if depth < maxdepth:
        for c in prim.GetAllChildren():
            dump(c, depth + 1, maxdepth)

for body in ('FL_foot', 'FL_calf', 'base'):
    print(f'==== /World/go2/{body} ====')
    dump(stage.GetPrimAtPath(f'/World/go2/{body}'), 0, 3)

# 另外数: 全 stage 有 PhysicsCollisionAPI 的（含 prototype）
n = 0
for p in stage.Traverse():
    if p.HasAPI('PhysicsCollisionAPI'):
        n += 1
        if n <= 3:
            print('COLLISION:', p.GetPath())
print('HasAPI 探测总数:', n)
simulation_app.close()
