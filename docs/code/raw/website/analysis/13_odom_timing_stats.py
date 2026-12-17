"""Odometry staleness, backward pose jumps and control-loop timing on the 161 real runs.
Run time: a few seconds.
Out: .cache/out/odom_timing_stats.csv (one row per statistic) + .cache/out/odom_backjumps.csv (per run)."""
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

import common as C

R = pd.read_csv(C.OUT / "run_metrics.csv")
K = pd.read_csv(C.OUT / "sensitivity_runs.csv")
q = R[R.env != "gazebo"]
rows = []


def add(name, value, note=""):
    rows.append(dict(statistic=name, value=value, note=note))


add("real runs", len(q))
add("stale-pose ticks, median % of moving ticks", round(q.stale_pct.median(), 2), "pose identical to previous tick, |v_cmd| > 0.02")
add("stale-pose ticks, IQR %", f"{q.stale_pct.quantile(.25):.2f}-{q.stale_pct.quantile(.75):.2f}")
add("stale-pose ticks, max % (run)", round(q.stale_pct.max(), 1), q.loc[q.stale_pct.idxmax(), "run_id"])
add("runs with a stale streak >= 0.25 s (5 ticks)", int((q.stale_max_streak >= 5).sum()))
# control-loop period from the logged time stamps (real robot: wall-clock 20 Hz timer, one row per tick)
dts, stds = [], []
for folder, run_id, csv, js in C.all_runs():
    if folder == "gazebo":
        continue
    d = np.diff(pd.read_csv(csv, usecols=["t"]).t.values)
    dts.append(d)
    stds.append(np.std(d))
dts = np.concatenate(dts)
add("loop period median (s)", round(float(np.median(dts)), 4), f"all {len(dts)} logged tick intervals of the real runs")
add("loop period mean (s)", round(float(np.mean(dts)), 4), "same intervals")
add("loop period, per-run standard deviation, median over runs (ms)", round(float(np.median(stds)) * 1000, 2), "")
# Gazebo: rows per simulated time stamp (the /clock moves in 0.1 s jumps)
per = []
for folder, run_id, csv, js in C.all_runs():
    if folder != "gazebo":
        continue
    t = pd.read_csv(csv, usecols=["t"]).t.values
    _, counts = np.unique(np.round(t, 6), return_counts=True)
    per.append(dict(run=run_id, two=float(np.mean(counts == 2)), step=float(np.median(np.diff(np.unique(np.round(t, 6)))))))
per = pd.DataFrame(per)
add("Gazebo logs: share of time stamps with exactly 2 rows, lowest over the 20 runs", round(per.two.min(), 3),
    "the 20 Hz node runs twice per 0.1 s jump of the simulated clock")
add("Gazebo logs: median step between time stamps (s)", round(float(per.step.median()), 3), "")
dtmax = {f: q[q.folder == f].dt_max.max() for f in ("ros", "real", "slower_real", "slow_uneven")}
for f, v in dtmax.items():
    add(f"largest gap between logged ticks, {f} (s)", round(v, 4))
add("runs whose largest tick gap > 0.1 s", int((q.dt_max > 0.1).sum()))
# backward pose jumps (isolated): recompute
bj = []
for folder, run_id, csv, js in C.all_runs():
    if folder == "gazebo":
        continue
    df = pd.read_csv(csv)
    th = df.theta.values[:-1]
    ds = np.cos(th) * np.diff(df.x.values) + np.sin(th) * np.diff(df.y.values)
    v = df.v_cmd.values
    fwd = np.array([np.all(v[max(0, k - 10):k + 1] > 0.05) for k in range(len(ds))])
    iso = np.array([k > 0 and k < len(ds) - 1 and ds[k] < -0.003 and ds[k - 1] > 0.002 and ds[k + 1] > 0.002 and fwd[k]
                    for k in range(len(ds))])
    bj.append(dict(run_id=run_id, glitches=int(iso.sum()), worst_mm=float(ds[iso].min() * 1000) if iso.any() else np.nan))
B = pd.DataFrame(bj)
B.to_csv(C.OUT / "odom_backjumps.csv", index=False, float_format="%.8g")
add("runs with >= 1 isolated backward pose jump > 3 mm", f"{int((B.glitches > 0).sum())} of {len(B)}",
    "forward motion commanded for 0.5 s, forward displacement on the ticks before and after")
add("isolated backward pose jumps, total", int(B.glitches.sum()))
add("isolated backward pose jumps, size range (mm)", f"{-B.worst_mm.max():.1f}-{-B.worst_mm.min():.1f}")
ks = K[K.env != "gazebo"]
add("command jump after an odometry stall / other ticks, median ratio (all real runs)", round(ks.stall_ratio.median(), 2))
for ck in ("lab8", "lab8_tuned", "rl_lab8_op", "rl_lab8_smo", "pp"):
    g = ks[(ks.ckey == ck) & (ks.speed == "slow")]
    add(f"mean |dw| on the tick after a stall, {ck}, slow paths (rad/s), median over runs",
        round(g.dw_after_stall.median(), 3), f"other ticks {g.dw_other.median():.3f}; n runs {len(g)}")
O = pd.DataFrame(rows)
O.to_csv(C.OUT / "odom_timing_stats.csv", index=False)
print(O.to_string())
