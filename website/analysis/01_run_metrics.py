"""Per-run labels and metrics for all 181 logged runs (161 real robot, 20 Gazebo).

Folders: runs/gazebo 20, runs/real 58, runs/slower_real 60, runs/slow_uneven 39, runs/ros 4.
Window: t <= reference duration (as track.py's RMS and fig_real.py's jitter), except distance_m and
freeze_max_s (whole log) and saturated_pct (the logged value, track.py:389, all rows).
Checks: the recomputed RMS equals the logged offset_point_rms_err_cm (< 1e-3 cm) for every run,
and the labels (controller key, path, environment) and the jitter equal the team's own run index
presentation/data/real_runs.csv for all 181 runs.
Out: .cache/out/run_metrics.csv (one row per run).
"""
import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

gifs = pd.read_csv(C.INPUTS / "gif_runs.csv").set_index("run_id")
rows = []
for folder, run_id, csv, js in C.all_runs():
    meta = C.classify(folder, run_id, js)
    df = C.load_csv(csv)
    act = (df.t <= meta["ref_s"]).values
    gz = folder == "gazebo"
    # repo definition: mean |dw| over the logged rows (Gazebo: 2 rows per 0.1 s tick)
    w_rows = df.w_cmd.values[act]
    jit_rows = float(np.mean(np.abs(np.diff(w_rows))))
    ap = C.applied_commands(df[act], gz)
    dt_nom = 0.1 if gz else C.DT
    m = C.command_metrics(ap.t.values, ap.v_cmd.values, ap.w_cmd.values, dt_nom, thd=ap.thetadot_d.values)
    # mean |w(t + 0.1 s) - w(t)|: same time step for 20 Hz real logs and 10 Hz Gazebo commands
    lag = 1 if gz else 2
    m["jit_100ms"] = float(np.mean(np.abs(ap.w_cmd.values[lag:] - ap.w_cmd.values[:-lag])))
    # within-pair change (Gazebo): the policy re-plans on the same pose (only memory = prev command)
    if gz:
        g = df[act].groupby(np.round(df[act].t.values, 6))
        pair = g.w_cmd.agg(lambda s: abs(s.iloc[-1] - s.iloc[0]) if len(s) == 2 else np.nan)
        m["gz_within_pair_dw"] = float(np.nanmean(pair))
    err = df.err.values[act]
    st, streak = (np.nan, 0) if gz else C.stale_stats(df, act)
    # longest stretch over the whole log (path + settling) in which no new pose arrived while the robot was told to move
    freeze = 0.0
    if not gz:
        same = (np.diff(df.x.values) == 0) & (np.diff(df.y.values) == 0) & (np.diff(df.theta.values) == 0)
        mov = np.abs(df.v_cmd.values[1:]) > 0.02
        k = best_k = 0
        for f_ in same & mov:
            k = k + 1 if f_ else 0
            best_k = max(best_k, k)
        freeze = best_k * C.DT
    gif = gifs.gif.get(run_id, "")
    rows.append(dict(
        **{k: meta[k] for k in ("folder", "run_id", "env", "floor", "session", "speed", "shape", "size", "path",
                               "controller", "ckey", "family", "label", "ref_s", "end_reason", "floor_uncertain")},
        when=meta["when"].isoformat(sep=" ") if meta["when"] else "",
        policy_file=Path(js["policy"]).name if js.get("policy") else "",
        run_s=float(js["run_duration_s"]), saturated_pct=float(js["saturated_pct"]),
        distance_m=float(np.sum(np.hypot(np.diff(df.x.values), np.diff(df.y.values)))),
        rms_cm=C.rms(err) * 100, rms_logged_cm=meta["rms_logged"], max_cm=float(err.max() * 100),
        final_cm=float(df.err.values[-1] * 100), jit_rows=jit_rows, **m,
        heading_wobble_deg=C.heading_wobble_deg(ap.t.values, ap.theta.values),
        ref_heading_wobble_deg=C.heading_wobble_deg(ap.t.values, ap.theta_d.values),
        lat_wobble_cm=C.lateral_wobble_cm(ap, dt_nom),
        stale_pct=st, stale_max_streak=streak, freeze_max_s=freeze,
        dt_max=float(np.diff(df.t.values).max()), n_rows=int(len(df)),
        pose_source=js.get("pose_source", ""),
        max_abs_pitch_deg=js.get("max_abs_pitch_deg", np.nan), min_tip_margin_mm=js.get("min_tip_margin_mm", np.nan),
        gif=gif, replay_mp4=("assets/runs/" + gif[len("runs/"):-len(".gif")] + ".mp4") if gif else "",
    ))

R = pd.DataFrame(rows)
assert len(R) == 181, len(R)
assert (R.rms_cm - R.rms_logged_cm).abs().max() < 1e-3, (R.rms_cm - R.rms_logged_cm).abs().max()
assert R.gif.astype(bool).sum() == 110, R.gif.astype(bool).sum()

# cross-check against the presentation's run index (same classification, same jitter definition)
ref = pd.read_csv(C.ROOT / "presentation/data/real_runs.csv").set_index("run_id")
chk = R.set_index("run_id").join(ref[["ckey", "path", "env", "jitter"]].add_suffix("_pres"))
ck = chk.ckey == chk.ckey_pres
assert ck.all(), chk[~ck][["ckey", "ckey_pres"]]
assert (chk.path == chk.path_pres).all()
env_ok = (chk.env == chk.env_pres) | ((chk.folder == "ros") & (chk.env_pres == "ros_early"))
assert env_ok.all()
assert (chk.jit_rows - chk.jitter_pres).abs().max() < 6e-5, (chk.jit_rows - chk.jitter_pres).abs().max()   # 4 decimals
R.to_csv(C.OUT / "run_metrics.csv", index=False, float_format="%.8g")
print(f"wrote {C.OUT / 'run_metrics.csv'}: {len(R)} runs; RMS matches the logs; labels and jitter match "
      f"presentation/data/real_runs.csv for all {len(R)}")
