#!/usr/bin/env python3
"""Compare play.py obs recording vs bridge (deployment) obs recording.

Both CSVs: t,o0..o64 — 65-dim student obs at policy rate (50Hz).
Compares per-segment statistics over the settled window (skip initial drop-in)
and flags segments with distribution mismatch.

Usage: python3 compare_obs.py /tmp/go2_obs_play.csv /tmp/go2_obs_bridge.csv
"""
import sys

import numpy as np

SEGMENTS = [
    ("base_lin_vel", 0, 3),
    ("base_root_pos", 3, 6),
    ("base_ang_vel*0.2", 6, 9),
    ("projected_gravity", 9, 12),
    ("vel_cmd", 12, 15),
    ("h_cmd/base_h", 15, 17),
    ("joint_pos_rel", 17, 29),
    ("joint_vel*0.05", 29, 41),
    ("joint_effort*0.01", 41, 53),
    ("last_action", 53, 65),
]


def load(path, skip_s, take_s):
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    t, o = d[:, 0], d[:, 1:]
    i0 = np.searchsorted(t, t[0] + skip_s)
    i1 = np.searchsorted(t, t[0] + skip_s + take_s) or len(t)
    return t[i0:i1], o[i0:i1], t[-1] - t[0]


def main(play_path, bridge_path, skip_s=3.0, take_s=7.0):
    tp, op, span_p = load(play_path, skip_s, take_s)
    tb, ob, span_b = load(bridge_path, skip_s, take_s)
    print(f"play  : {len(tp)} ticks, total span {span_p:.1f}s, window t=[{skip_s},{skip_s+take_s}]s")
    print(f"bridge: {len(tb)} ticks, total span {span_b:.1f}s, window t=[{skip_s},{skip_s+take_s}]s")
    if len(tp) < 50 or len(tb) < 50:
        print("WARN: short window (recording fell early?)")
    print()
    print(f"{'segment':<18} {'play mean±std':>22} {'bridge mean±std':>22}  verdict")
    for name, a, b in SEGMENTS:
        pm, ps = op[:, a:b].mean(), op[:, a:b].std()
        bm, bs = ob[:, a:b].mean(), ob[:, a:b].std()
        # 分布差异判定: 均值差 > 2x(两者std大者+0.02) 或 std 差 > 5x(小者+0.02)
        mean_gap = abs(pm - bm)
        std_ref = max(ps, bs, 0.02)
        std_gap = max(ps, bs) / (min(ps, bs) + 0.02)
        flag = "  <-- DIFF" if (mean_gap > 2 * std_ref or std_gap > 5) else ""
        print(f"{name:<18} {pm:>+11.3f}±{ps:<10.3f} {bm:>+11.3f}±{bs:<10.3f}{flag}")
    # per-element joint detail
    print()
    print("per-element mean (joint_pos_rel / joint_vel / effort / action):")
    labels = [f"{i}" for i in range(12)]
    for name, a in [("jpos", 17), ("jvel", 29), ("jeff", 41), ("act", 53)]:
        pm = op[:, a:a + 12].mean(axis=0)
        bm = ob[:, a:a + 12].mean(axis=0)
        diffs = pm - bm
        worst = np.argsort(-np.abs(diffs))[:4]
        detail = "  ".join(f"[{i}]{pm[i]:+.2f}/{bm[i]:+.2f}" for i in worst)
        print(f"  {name}: worst diffs (play/bridge): {detail}")


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "/tmp/go2_obs_play.csv"
    b = sys.argv[2] if len(sys.argv) > 2 else "/tmp/go2_obs_bridge.csv"
    skip = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
    take = float(sys.argv[4]) if len(sys.argv) > 4 else 7.0
    main(a, b, skip, take)
