#!/usr/bin/env python3
"""对比 play 与 bridge 两份 12 维策略输出日志（t,a0..a11，50Hz）。

用法: python3 compare_act.py [play.csv] [bridge.csv] [tmax秒]
默认: /tmp/go2_act_play.csv /tmp/go2_act_bridge.csv 2.0
"""
import sys

import numpy as np

NAMES = ['FLhip', 'FRhip', 'RLhip', 'RRhip',
         'FLthi', 'FRthi', 'RLthi', 'RRthi',
         'FLcal', 'FRcal', 'RLcal', 'RRcal']


def load(path, tmax):
    d = np.loadtxt(path, delimiter=',', skiprows=1)
    if d.ndim == 1:
        d = d[None, :]
    return d[d[:, 0] <= tmax]


def main():
    p_path = sys.argv[1] if len(sys.argv) > 1 else '/tmp/go2_act_play.csv'
    b_path = sys.argv[2] if len(sys.argv) > 2 else '/tmp/go2_act_bridge.csv'
    tmax = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    p, b = load(p_path, tmax), load(b_path, tmax)
    print(f'play  : {len(p)} ticks <= {tmax}s')
    print(f'bridge: {len(b)} ticks <= {tmax}s')
    if len(p) < 2 or len(b) < 2:
        print('太短，检查两份文件是否都已生成')
        return
    pm, ps = p[:, 1:].mean(0), p[:, 1:].std(0)
    bm, bs = b[:, 1:].mean(0), b[:, 1:].std(0)
    print(f"\n{'joint':<7} {'play mean±std':>17} {'bridge mean±std':>18} gap")
    for i in range(12):
        gap = pm[i] - bm[i]
        flag = '  <-- DIFF' if abs(gap) > 1.0 else ''
        print(f'{NAMES[i]:<7} {pm[i]:>+8.2f}±{ps[i]:<7.2f} {bm[i]:>+9.2f}±{bs[i]:<7.2f} {gap:+.2f}{flag}')
    print('\n前 5 拍逐拍对比（12 维绝对值最大分量）：')
    for k in range(5):
        pr = np.abs(p[k, 1:]).max() if k < len(p) else float('nan')
        br = np.abs(b[k, 1:]).max() if k < len(b) else float('nan')
        print(f'  tick{k}: play_absmax={pr:6.2f}   bridge_absmax={br:6.2f}')


if __name__ == '__main__':
    main()
