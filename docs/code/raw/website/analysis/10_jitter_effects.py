"""Does the turn-command chatter matter? Real-robot slow-path runs (Dec 8-9, flat + uneven),
grouped by whether the controller chatters, and per-run correlations.

Groups (by controller, from the real slow-path medians of out/run_metrics.csv):
    smooth     lab8, pp, rl_lab8_smo, rl_pp_smo        (median jitter <= 0.06 rad/s per step)
    chattering lab8_tuned, pp_tuned, rl_lab8_v1, rl_lab8_dec9, rl_lab8_op, rl_pp_v1, rl_pp_dec9, rl_pp_op
Per group: runs, median RMS, share of runs > 5 cm RMS, share that did not reach the goal, median %
of ticks with a commanded wheel >= 0.19 m/s, median heading wobble.
Correlations over runs (Spearman; floor-uncertain runs left out): jitter vs wheel019, jitter vs RMS,
wheel019 vs RMS, jitter vs heading wobble, odometry stalls vs jitter.
Run time: a few seconds.
Out: .cache/out/jitter_effects_groups.csv, .cache/out/jitter_effects_corr.csv
"""
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import common as C

R = pd.read_csv(C.OUT / "run_metrics.csv")
q = R[(R.speed == "slow") & (R.env != "gazebo")].copy()
SMOOTH = ["lab8", "pp", "rl_lab8_smo", "rl_pp_smo"]
q["group"] = np.where(q.ckey.isin(SMOOTH), "smooth", "chattering")
med = q.groupby("ckey").jit_mean.median()
assert (med[SMOOTH] <= 0.06).all() and (med.drop(SMOOTH) >= 0.09).all(), med
rows = []
for (grp, flo), g in q.groupby(["group", q.floor_uncertain]):
    pass
for grp, g in q.groupby("group"):
    for incl, gg in (("all", g), ("no_floor_uncertain", g[~g.floor_uncertain])):
        rows.append(dict(group=grp, runs=incl, n=len(gg), controllers=",".join(sorted(gg.ckey.unique())),
                         jit_median=gg.jit_mean.median(), rms_median_cm=gg.rms_cm.median(),
                         gt5cm=int((gg.rms_cm > 5).sum()), gt5cm_pct=float((gg.rms_cm > 5).mean() * 100),
                         no_goal=int((gg.end_reason != "goal reached").sum()),
                         no_goal_pct=float((gg.end_reason != "goal reached").mean() * 100),
                         wheel019_median=gg.wheel019.median(), v_lim_median=gg.v_lim.median(),
                         heading_wobble_median_deg=gg.heading_wobble_deg.median(),
                         w_rev_rate_median=gg.w_rev_rate.median(), stale_median=gg.stale_pct.median()))
Gp = pd.DataFrame(rows)
Gp.to_csv(C.OUT / "jitter_effects_groups.csv", index=False, float_format="%.8g")
cr = []
qc = q[~q.floor_uncertain]          # website floor rule: the 3 floor-uncertain runs are left out of statistics
for a, b in (("jit_mean", "wheel019"), ("jit_mean", "rms_cm"), ("wheel019", "rms_cm"), ("jit_mean", "heading_wobble_deg"),
             ("stale_pct", "jit_mean"), ("jit_mean", "v_lim")):
    rho, p = spearmanr(qc[a], qc[b])
    cr.append(dict(x=a, y=b, n=len(qc), spearman=rho, p=p))
    for grp, g in qc.groupby("group"):
        rho, p = spearmanr(g[a], g[b])
        cr.append(dict(x=a, y=b, n=len(g), spearman=rho, p=p, subset=grp))
Cr = pd.DataFrame(cr)
Cr.to_csv(C.OUT / "jitter_effects_corr.csv", index=False, float_format="%.8g")
pd.set_option("display.width", 250)
print(Gp.round(3).to_string())
print(Cr.round(3).to_string())
# stale odometry within controller: does a run with more stalls chatter more? (Spearman per controller)
for ck, g in qc.groupby("ckey"):
    if len(g) >= 5:
        rho, p = spearmanr(g.stale_pct, g.jit_mean)
        print(f"{ck:14s} n={len(g):2d} stale vs jitter rho={rho:5.2f} p={p:.2f}")
