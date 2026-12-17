"""Uneven floor vs flat floor on the real robot (Dec 9), and what the robot's IMU recorded.

Runs (labels from .cache/out/run_metrics.csv, 01_run_metrics.py): the slow sine / spiral / star runs
on the flat floor (runs/slower_real, Dec 8-9) and on the uneven floor (Dec 9: runs/slow_uneven + the
Lab 8 star_slow run filed in runs/real whose IMU says uneven). Left out: the v1 residual policies
(never driven on the uneven floor), star_round_slow (not driven there) and the 3 floor-uncertain
Lab 8 runs. A cell = controller version x path with runs on both floors (median RMS per floor).
Sign test: is the uneven median higher in more cells than chance (binomial, p = 0.5)?
IMU (runs whose log has the IMU columns): rows logged before the first IMU message (g_fwd = g_left
= 0) are dropped; pitch / roll change = largest |angle - its median over the first second|; tip
margin = the node's tip_margin_mm (track.py:341-345).
Run time: a few seconds.
Out: .cache/out/uneven_cells.csv, uneven_summary.csv, imu_runs.csv, imu_summary.csv
"""
import sys

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

import common as C  # noqa: E402

TRAJ = ["sine_slow", "spiral_slow", "star_slow"]
R = C.read_out("run_metrics.csv")
U = R[R.env.isin(["real_flat", "real_uneven"]) & R.path.isin(TRAJ) & R.floor.isin(["flat", "uneven"])
      & ~R.ckey.isin(["rl_lab8_v1", "rl_pp_v1"])].copy()
cells = []
for (ck, path), g in U.groupby(["ckey", "path"]):
    f, u = g[g.floor == "flat"], g[g.floor == "uneven"]
    if not len(f) or not len(u):
        continue
    cells.append(dict(ckey=ck, label=C.SHORT[ck], path=path, n_flat=len(f), n_uneven=len(u),
                      flat_median_cm=f.rms_cm.median(), flat_min_cm=f.rms_cm.min(), flat_max_cm=f.rms_cm.max(),
                      uneven_median_cm=u.rms_cm.median(), uneven_min_cm=u.rms_cm.min(), uneven_max_cm=u.rms_cm.max(),
                      flat_goal=int((f.end_reason == "goal reached").sum()),
                      uneven_goal=int((u.end_reason == "goal reached").sum()),
                      uneven_over_flat=u.rms_cm.median() / f.rms_cm.median()))
Cl = pd.DataFrame(cells)
Cl["order"] = Cl.ckey.map({k: i for i, k in enumerate(C.ORDER)})
Cl = Cl.sort_values(["order", "path"]).drop(columns="order")
Cl.to_csv(C.OUT / "uneven_cells.csv", index=False, float_format="%.8g")
n_up = int((Cl.uneven_median_cm > Cl.flat_median_cm).sum())
uu, ff = U[U.floor == "uneven"], U[U.floor == "flat"]
S = [dict(statistic="cells (controller version x slow path driven on both floors)", value=len(Cl)),
     dict(statistic="cells where the uneven-floor median is higher", value=n_up),
     dict(statistic="median of uneven / flat median ratios", value=float(Cl.uneven_over_flat.median())),
     dict(statistic="smallest uneven / flat ratio", value=float(Cl.uneven_over_flat.min())),
     dict(statistic="largest uneven / flat ratio", value=float(Cl.uneven_over_flat.max())),
     dict(statistic="geometric mean of the ratios", value=float(np.exp(np.log(Cl.uneven_over_flat).mean()))),
     dict(statistic="sign test p, two-sided", value=float(binomtest(n_up, len(Cl), 0.5).pvalue)),
     dict(statistic="sign test p, one-sided (uneven worse)", value=float(binomtest(n_up, len(Cl), 0.5, alternative="greater").pvalue)),
     dict(statistic="uneven-floor runs (all controllers, sine/spiral/star slow)", value=len(uu)),
     dict(statistic="uneven-floor runs that reached the goal", value=int((uu.end_reason == "goal reached").sum())),
     dict(statistic="median RMS of all uneven-floor runs, cm", value=float(uu.rms_cm.median())),
     dict(statistic="flat-floor runs of the same controllers and paths", value=len(ff)),
     dict(statistic="median RMS of those flat-floor runs, cm", value=float(ff.rms_cm.median())),
     dict(statistic="worst uneven-floor run, cm", value=float(uu.rms_cm.max()))]
for t in TRAJ:
    g = uu[uu.path == t]
    b = g.loc[g.rms_cm.idxmin()]
    S.append(dict(statistic=f"best uneven-floor run on {t}, cm ({b.label}, {b.run_id})", value=float(b.rms_cm)))
pd.DataFrame(S).to_csv(C.OUT / "uneven_summary.csv", index=False, float_format="%.8g")

# ------------------------------------------------------------------ IMU
rows = []
for r in U.itertuples():
    df = pd.read_csv(C.RUNS / r.folder / f"{r.run_id}.csv")
    if "pitch_deg" not in df.columns:
        continue
    pre = (df.g_fwd == 0) & (df.g_left == 0)
    df = df[~pre]
    rest = df[df.t <= 1.0]
    rows.append(dict(floor=r.floor, run_id=r.run_id, ckey=r.ckey, label=r.label, path=r.path,
                     pitch_change_deg=float((df.pitch_deg - rest.pitch_deg.median()).abs().max()),
                     roll_change_deg=float((df.roll_deg - rest.roll_deg.median()).abs().max()),
                     max_abs_pitch_deg=float(df.pitch_deg.abs().max()), max_abs_roll_deg=float(df.roll_deg.abs().max()),
                     min_tip_margin_mm=float(df.tip_margin_mm.min()), imu_rows_dropped=int(pre.sum())))
I = pd.DataFrame(rows)
I.to_csv(C.OUT / "imu_runs.csv", index=False, float_format="%.8g")
IS = (I.groupby("floor").agg(runs=("run_id", "size"), pitch_change_median_deg=("pitch_change_deg", "median"),
                             pitch_change_max_deg=("pitch_change_deg", "max"), roll_change_median_deg=("roll_change_deg", "median"),
                             roll_change_max_deg=("roll_change_deg", "max"), tip_margin_median_mm=("min_tip_margin_mm", "median"),
                             tip_margin_lowest_mm=("min_tip_margin_mm", "min"))
      .reset_index())
IS.to_csv(C.OUT / "imu_summary.csv", index=False, float_format="%.8g")
pd.set_option("display.width", 250)
print(Cl.round(3).to_string())
print(pd.DataFrame(S).to_string())
print(IS.round(2).to_string())
