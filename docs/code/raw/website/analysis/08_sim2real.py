"""Sim-to-real tables: the same controller (same policy file) on the same path in MuJoCo, the
Gazebo-like stand-in, Gazebo itself (logs), the real-like and the log-identified models, and on the
real robot (flat floor; uneven floor separately). Error = RMS of the tracked point, cm, t <= ref end.

Inputs: .cache/out/sim_metrics_all.csv, sim_metrics_identified.csv (simulations, 02 / 07),
        .cache/out/run_metrics.csv (181 logs, 01).
Out:
  .cache/out/s2r_by_path.csv        one row per (controller, path): sims, Gazebo log, real n/median/min/max
  .cache/out/s2r_by_controller.csv  per controller and floor/speed: median over runs of real / sim ratios
                             (each run divided by the same controller on the same path), n runs
  .cache/out/s2r_rank.csv           Spearman rank correlation between real medians and each simulator's
                             prediction (slow paths, flat floor; controllers with >= 3 runs)
  .cache/out/jitter_real_vs_sim.csv real vs simulated turn-command jitter by controller (slow paths)
  .cache/out/jitter_prediction.csv  how well each simulator's jitter predicts the real jitter (log-correlation, Spearman)
The 3 floor-uncertain Lab 8 sine_slow runs (fig_real.py FLOOR_UNCERTAIN) are left out of flat
statistics (they are listed in out/run_metrics.csv).
Run time: a few seconds.
"""
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import common as C

S = pd.concat([pd.read_csv(C.OUT / "sim_metrics_all.csv"), pd.read_csv(C.OUT / "sim_metrics_identified.csv")])
R = pd.read_csv(C.OUT / "run_metrics.csv")
R = R[~R.floor_uncertain]
SIMS = ["ideal", "mujoco", "gzlate", "delay50", "reallike", "reallike_d2", "identified", "identified_b"]
sim_rms = S.pivot_table(index=["ckey", "path"], columns="sim", values="rms_cm")
sim_jit = S.pivot_table(index=["ckey", "path"], columns="sim", values="jit_mean")

# ------------------------------------------------------------------ by path
rows = []
for (ck, path), g in R[R.env != "gazebo"].groupby(["ckey", "path"]):
    row = dict(ckey=ck, path=path)
    for sname in SIMS:
        row[f"{sname}_cm"] = sim_rms.loc[(ck, path), sname] if (ck, path) in sim_rms.index else np.nan
    gz = R[(R.env == "gazebo") & (R.ckey == ck) & (R.path == path)]
    row["gazebo_log_cm"] = gz.rms_cm.iloc[0] if len(gz) else np.nan
    for env in ("real_flat", "real_uneven"):
        q = g[g.env == env]
        row[f"{env}_n"] = len(q)
        row[f"{env}_median_cm"] = q.rms_cm.median() if len(q) else np.nan
        row[f"{env}_min_cm"] = q.rms_cm.min() if len(q) else np.nan
        row[f"{env}_max_cm"] = q.rms_cm.max() if len(q) else np.nan
        row[f"{env}_goal"] = int((q.end_reason == "goal reached").sum())
    rows.append(row)
# Gazebo-only rows (controller/path pairs driven in Gazebo but never on the robot)
for _, gzr in R[R.env == "gazebo"].iterrows():
    if not any((r["ckey"] == gzr.ckey) and (r["path"] == gzr.path) for r in rows):
        row = dict(ckey=gzr.ckey, path=gzr.path, gazebo_log_cm=gzr.rms_cm)
        for sname in SIMS:
            row[f"{sname}_cm"] = sim_rms.loc[(gzr.ckey, gzr.path), sname]
        rows.append(row)
BP = pd.DataFrame(rows)
BP["real_over_mujoco"] = BP.real_flat_median_cm / BP.mujoco_cm
BP["real_over_reallike"] = BP.real_flat_median_cm / BP.reallike_cm
BP["real_over_identified"] = BP.real_flat_median_cm / BP.identified_cm
BP["gazebo_over_mujoco"] = BP.gazebo_log_cm / BP.mujoco_cm
BP["order"] = BP.ckey.map({k: i for i, k in enumerate(C.ORDER)})
BP = BP.sort_values(["order", "path"]).drop(columns="order")
BP.to_csv(C.OUT / "s2r_by_path.csv", index=False, float_format="%.8g")

# ------------------------------------------------------------------ per controller ratios (run-level)
rr = []
for _, r in R[R.env != "gazebo"].iterrows():
    k = (r.ckey, r.path)
    if k not in sim_rms.index:
        continue
    rr.append(dict(ckey=r.ckey, env=r.env, speed=r.speed, run_id=r.run_id, rms_cm=r.rms_cm,
                   **{f"ratio_{s}": r.rms_cm / sim_rms.loc[k, s] for s in SIMS},
                   **{f"jit_ratio_{s}": r.jit_mean / sim_jit.loc[k, s] for s in SIMS}))
RR = pd.DataFrame(rr)
agg = {"n": ("run_id", "size"), "real_median_cm": ("rms_cm", "median")}
for s in ("mujoco", "gzlate", "reallike", "identified"):
    agg[f"ratio_{s}_med"] = (f"ratio_{s}", "median")
BC = RR.groupby(["env", "speed", "ckey"]).agg(**agg).reset_index()
BC["order"] = BC.ckey.map({k: i for i, k in enumerate(C.ORDER)})
BC = BC.sort_values(["env", "speed", "order"]).drop(columns="order")
BC.to_csv(C.OUT / "s2r_by_controller.csv", index=False, float_format="%.8g")

# ------------------------------------------------------------------ rank agreement (slow, flat)
slow = ["sine_slow", "spiral_slow", "star_slow", "star_round_slow"]
q = R[(R.env == "real_flat") & (R.speed == "slow")]
real_med = q.groupby("ckey").rms_cm.median()
nrun = q.groupby("ckey").size()
keep = nrun[nrun >= 3].index
pred = S[S.path.isin(slow)].groupby(["ckey", "sim"]).rms_cm.mean().unstack("sim")
rk = []
for s in SIMS:
    a = real_med.loc[keep]
    b = pred.loc[keep, s]
    rho, p = spearmanr(a, b)
    rk.append(dict(sim=s, n_controllers=len(keep), spearman_rho=rho, p_value=p))
RK = pd.DataFrame(rk)
RK.to_csv(C.OUT / "s2r_rank.csv", index=False, float_format="%.8g")

# ------------------------------------------------------------------ jitter real vs sim (slow paths)
js = S[S.path.isin(slow)].groupby(["ckey", "sim"]).jit_mean.median().unstack("sim")
jr = []
for ck in [k for k in C.ORDER if k in js.index]:
    d = dict(ckey=ck, label=C.LABEL[ck])
    for s in SIMS:
        d[f"sim_{s}"] = js.loc[ck, s]
    for env in ("real_flat", "real_uneven"):
        g = R[(R.env == env) & (R.speed == "slow") & (R.ckey == ck)]
        d[f"{env}_n"] = len(g)
        d[f"{env}_jit_median"] = g.jit_mean.median() if len(g) else np.nan
        d[f"{env}_jit_min"] = g.jit_mean.min() if len(g) else np.nan
        d[f"{env}_jit_max"] = g.jit_mean.max() if len(g) else np.nan
    jr.append(d)
JR = pd.DataFrame(jr)
JR.to_csv(C.OUT / "jitter_real_vs_sim.csv", index=False, float_format="%.8g")
# how well each sim predicts the real jitter (log-scale correlation over controllers with real data)
ok = JR.real_flat_n >= 3
jp = []
for s in SIMS:
    r = np.corrcoef(np.log(JR.loc[ok, f"sim_{s}"]), np.log(JR.loc[ok, "real_flat_jit_median"]))[0, 1]
    rho = spearmanr(JR.loc[ok, f"sim_{s}"], JR.loc[ok, "real_flat_jit_median"])[0]
    jp.append(dict(sim=s, n_controllers=int(ok.sum()), log_corr=r, spearman_rho=rho))
    print(f"jitter prediction {s:13s} log-corr {r:6.3f}  spearman {rho:6.3f}  (n={ok.sum()} controllers)")
pd.DataFrame(jp).to_csv(C.OUT / "jitter_prediction.csv", index=False, float_format="%.8g")

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
print(RK.round(3).to_string())
print(BC.round(3).to_string())
