"""Diagnose OmniGraph instantiation inside Kit for the go2 ROS scene."""
import sys
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import omni.graph.core as og
from omni.kit.viewport.utility import get_active_viewport  # noqa: F401 (ensure kit ui exts)
import omni.usd

# enable ROS2 bridge before stage load
from isaacsim.core.utils.extensions import enable_extension
enable_extension("isaacsim.ros2.bridge")
enable_extension("omni.graph.bundle.action")
simulation_app.update()

import omni.kit.commands
ctx_usd = omni.usd.get_context()
ok = ctx_usd.open_stage("/workspace/go2_demo/deploy/go2_ros_tutorial.usda")
simulation_app.update()
print("open_stage ok:", ok)

stage = omni.usd.get_context().get_stage()
print("=== stage prims ===")
for p in ("/World", "/World/go2", "/World/Graph/ROS_JointStates", "/World/Graph/ROS_Odometry"):
    prim = stage.GetPrimAtPath(p)
    print(p, "valid:", prim.IsValid())

print("=== graph inspection ===")
all_graphs = og.get_all_graphs()
print("instantiated graph count:", len(all_graphs))
for g in all_graphs:
    print("graph object type:", type(g).__name__, "| attrs:", [a for a in dir(g) if 'path' in a.lower() or 'node' in a.lower() or 'error' in a.lower()][:10])
    for meth in ("get_path", "get_path_to_prims", "get_nodes", "get_error"):
        try:
            v = getattr(g, meth)()
            print("  ", meth, "->", v if meth != "get_nodes" else f"{len(v)} nodes")
        except Exception as e:
            print("  ", meth, "-> ERR:", e)

print("=== stepping sim ===")
from isaacsim.core.api import SimulationContext
import time as _time
ctx = SimulationContext.instance()
ctx.play()
_end = _time.time() + 90
while _time.time() < _end:
    ctx.step()
print("stepped for 90s, done")

simulation_app.close()
