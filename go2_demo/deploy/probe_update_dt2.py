"""Probe 2: mirror run_go2_scene.py exactly (open real stage, maybe GUI).

Usage: /isaac-sim/python.sh probe_update_dt2.py [--gui]
"""
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--gui", action="store_true")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": not args.gui})

import omni.timeline
import omni.kit.loop._loop as omni_loop

def set_loop_200(tag):
    _l = omni_loop.acquire_loop_interface()
    _l.set_manual_step_size(1.0 / 200.0)
    _l.set_manual_mode(True)
    print(f"[probe2] applied kit loop 1/200 ({tag})", flush=True)

def measure(n=20, tag=""):
    tl = omni.timeline.get_timeline_interface()
    app.update(); app.update()
    t0 = tl.get_current_time()
    for _ in range(n):
        app.update()
    t1 = tl.get_current_time()
    print(f"RESULT[gui={args.gui}] {tag}: per-update advance = {(t1-t0)/n*1000:.4f} ms", flush=True)

app.update()
set_loop_200("before open_stage")

import omni.usd
ok = omni.usd.get_context().open_stage("/workspace/go2_demo/deploy/go2_ros_tutorial.usda")
app.update()
print("[probe2] open_stage ok:", ok, flush=True)

tl = omni.timeline.get_timeline_interface()
tl.play()
app.update()

measure(tag="after open_stage, knobs set once")

set_loop_200("re-apply after open_stage")
measure(tag="after re-apply")

app.close()
print("[probe2] done", flush=True)
