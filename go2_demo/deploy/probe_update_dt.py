"""Probe: which knob controls per-app.update() sim-time advance in a standalone script.

Usage: /isaac-sim/python.sh probe_update_dt.py --knob none|loop|tcps|stage|all
"""
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--knob", default="none",
                    choices=["none", "loop", "tcps", "stage", "all"])
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

import omni.timeline
import omni.kit.loop._loop as omni_loop

tl = omni.timeline.get_timeline_interface()

if args.knob in ("loop", "all"):
    _l = omni_loop.acquire_loop_interface()
    _l.set_manual_step_size(1.0 / 200.0)
    _l.set_manual_mode(True)
    print("applied: kit loop manual step 1/200", flush=True)
if args.knob in ("tcps", "all", "stage"):
    tl.set_time_codes_per_second(200)
    print("applied: timeline time_codes_per_second 200", flush=True)
if args.knob in ("stage", "all"):
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    stage.SetTimeCodesPerSecond(200)
    print("applied: stage SetTimeCodesPerSecond 200", flush=True)

tl.play()
app.update()          # let it start
app.update()
t0 = tl.get_current_time()
for _ in range(20):
    app.update()
t1 = tl.get_current_time()
per_ms = (t1 - t0) / 20.0 * 1000.0
print(f"RESULT knob={args.knob}: t0={t0} t1={t1} -> per-update advance = {per_ms:.4f} ms", flush=True)
app.close()
