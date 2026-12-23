"""Probe v3b: construct SimulationContext AFTER opening the real scene.

Order: open our stage -> SimulationContext(physics_dt=rendering_dt=1/200)
(which adopts the current stage) -> play -> measure. This mirrors Isaac Lab.
Usage: /isaac-sim/python.sh probe_v3.py
"""
from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import omni.timeline
from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.ros2.bridge")
enable_extension("omni.graph.bundle.action")
app.update()

import omni.usd
ok = omni.usd.get_context().open_stage("/workspace/go2_demo/deploy/go2_ros_tutorial.usda")
app.update()
print("[v3b] open_stage ok:", ok, flush=True)

from isaacsim.core.api import SimulationContext
sim_ctx = SimulationContext(physics_dt=1.0 / 200.0, rendering_dt=1.0 / 200.0)
print("[v3b] SimulationContext adopted stage, dt=1/200", flush=True)

tl = omni.timeline.get_timeline_interface()
tl.play()
app.update()
app.update()

t0 = tl.get_current_time()
for _ in range(40):
    app.update()
t1 = tl.get_current_time()
per_ms = (t1 - t0) / 40 * 1000.0
print(f"RESULT[v3b] per-update advance = {per_ms:.4f} ms (want 5.0000)", flush=True)

app.close()
print("[v3b] done", flush=True)
