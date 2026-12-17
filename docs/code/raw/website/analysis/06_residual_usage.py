"""How the residual RL policies use their correction band on the real robot (and in Gazebo).

For every logged run of a residual policy (rl_lab8_* / rl_pp_*), the base controller's command
is re-computed on the logged pose with the node's own code (Lab 8 k = 1, l = 0.10 m, or pure
pursuit tau 0.4 s, kv 4 / s, on the center reference rebuilt from the trajectory file), and
    res_w = w_cmd - w_base,  res_v = v_cmd - v_base  (the RL correction actually applied; it can be
            smaller than the band where the final clip to +-2 rad/s / +-0.22 m/s cut it)
Per run: share of ticks with the turn correction at a band edge (|res_w| >= dw - 0.01 rad/s),
the rate of edge-to-edge flips of the turn correction (+dw to -dw or back, per second), RMS of
res_w, and the same edge share for v (edge = within 1 mm/s). Gazebo logs: applied 10 Hz series.
Run time: about 10 seconds.
Out: .cache/out/residual_usage_runs.csv
"""
import sys

sys.dont_write_bytecode = True

import math

import numpy as np
import pandas as pd

import common as C

sys.path.insert(0, str(C.PKG))
from tb3_tracking import pure_pursuit as PPC  # noqa: E402
from tb3_tracking import rl_policy as P  # noqa: E402
from tb3_tracking.controllers import lab8_point_offset  # noqa: E402
from tb3_tracking.reference import Reference  # noqa: E402

rows = []
for folder, run_id, csv, js in C.all_runs():
    meta = C.classify(folder, run_id, js)
    ck = meta["ckey"]
    if not (ck.startswith("rl_lab8") or ck.startswith("rl_pp")):
        continue
    df = C.load_csv(csv)
    act = (df.t <= meta["ref_s"]).values
    gz = folder == "gazebo"
    d = C.applied_commands(df[act], gz)
    stem = {"star_full": "star_full"}.get(meta["path"], meta["path"])
    base = "pp" if ck.startswith("rl_pp") else "lab8"
    ref = Reference(C.TRAJ / f"{stem}.npz", center_l=C.L if base == "pp" else None)
    r0 = df.iloc[0]
    ref.set_origin((r0.x + C.L * math.cos(r0.theta), r0.y + C.L * math.sin(r0.theta), r0.theta))
    dv, dw = P.bounds(C.POLICY[ck])
    vb, wb = [], []
    for r in d.itertuples():
        pose = (r.x, r.y, r.theta)
        if base == "lab8":
            v, w = lab8_point_offset(pose, ref.sample(r.t)[0], 1.0, 1.0, C.L, w_max=2.0)
        else:
            v, w = PPC.pure_pursuit(pose, ref.sample(r.t, True)[0], ref.sample(r.t + P.PP_TAU, True)[0], P.PP_KV,
                                    w_max=2.0)
        vb.append(v), wb.append(w)
    rw = d.w_cmd.values - np.array(wb)
    rv = d.v_cmd.values - np.array(vb)
    clipped_w = np.abs(d.w_cmd.values) >= 2.0 - 1e-4
    edge_w = (np.abs(rw) >= dw - 0.01) & ~clipped_w
    edge_v = np.abs(rv) >= dv - 0.001
    s = np.where(rw >= dw - 0.01, 1, np.where(rw <= -(dw - 0.01), -1, 0))
    flips, last = 0, 0
    for x in s:
        if x != 0:
            if last != 0 and x != last:
                flips += 1
            last = x
    dur = d.t.values[-1] - d.t.values[0]
    rows.append(dict(run_id=run_id, env=meta["env"], speed=meta["speed"], path=meta["path"], ckey=ck, dv=dv, dw=dw,
                     edge_w_pct=float(edge_w.mean() * 100), edge_v_pct=float(edge_v.mean() * 100),
                     edge_flips_per_s=flips / dur, res_w_rms=C.rms(rw), res_w_rms_over_dw=C.rms(rw) / dw,
                     res_v_rms=C.rms(rv), rms_cm=float(C.rms(d.err.values) * 100)))
U = pd.DataFrame(rows)
U.to_csv(C.OUT / "residual_usage_runs.csv", index=False, float_format="%.8g")
pd.set_option("display.width", 250)
g = U.groupby(["env", "speed", "ckey"]).agg(n=("run_id", "size"), dw=("dw", "first"), edge_w=("edge_w_pct", "median"),
                                           flips=("edge_flips_per_s", "median"), res_w_rms=("res_w_rms", "median"),
                                           rel=("res_w_rms_over_dw", "median"), edge_v=("edge_v_pct", "median"))
print(g.round(3).to_string())
