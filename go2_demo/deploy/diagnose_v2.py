"""Diagnose v2: why do bridge nodes not publish? Inspect node status + context handle."""
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": True})

import omni.graph.core as og
from isaacsim.core.utils.extensions import enable_extension
enable_extension("isaacsim.ros2.bridge")
enable_extension("omni.graph.bundle.action")
simulation_app.update()

import omni.usd
ctx_usd = omni.usd.get_context()
ok = ctx_usd.open_stage("/workspace/go2_demo/deploy/go2_ros_tutorial.usda")
simulation_app.update()
print("open_stage ok:", ok)

# graph + node deep inspection
for graph in og.get_all_graphs():
    gpath = None
    for m in ("get_path_to_graph",):
        try: gpath = getattr(graph, m)()
        except Exception: pass
    print("\nGRAPH", gpath)
    for n in graph.get_nodes():
        name = str(n.get_prim_path()) if hasattr(n, "get_prim_path") else "?"
        try:
            tname = n.get_type_name()
        except Exception:
            tname = "?"
        line = f"  {name:60s} type={tname}"
        # read ROS2Context context handle
        if "ROS2Context" in tname:
            try:
                attr = n.get_attribute("outputs:context")
                og.Controller.evaluate_all_graphs()
                val = og.Controller.get(attr)
                line += f" context_handle={val}"
            except Exception as e:
                line += f" ctx_read_ERR={e}"
        print(line)

from isaacsim.core.api import SimulationContext
import time as _time
sim = SimulationContext.instance()
sim.play()
t0 = _time.time()
i = 0
while _time.time() - t0 < 45:
    sim.step()
    i += 1
    if i % 400 == 0:
        # print context handle after stepping + any node in error
        g = og.get_all_graphs()[0]
        ctx_node = [n for n in g.get_nodes() if "ROS2Context" in str(n.get_type_name())]
        if ctx_node:
            try:
                val = og.Controller.get(ctx_node[0].get_attribute("outputs:context"))
            except Exception as e:
                val = f"ERR {e}"
            print(f"step {i}: physics steps done, context_handle={val}")
simulation_app.close()
