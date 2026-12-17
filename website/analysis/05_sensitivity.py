"""How strongly does each controller react to pose noise and to its own last command?
Finite-difference sensitivities of the turn command w at the logged real-robot states.

For each real run of every controller (Lab 8, PP, tuned, all RL versions), at every 2nd tick of
the active window, the controller is re-evaluated on the logged state with the repo's own code
(tb3_tracking: lab8_point_offset, lab8_tuned, pure_pursuit, rl_policy.observe/mlp/command;
reference rebuilt with tb3_tracking.reference.Reference from the trajectory file and the run's
start pose; RL 'prev' = the previous logged command, exactly what Policy.prev holds), then:
    K_lat   dw / d(robot shifted 1 mm to its left)          rad/s per cm
    K_fwd   dw / d(robot shifted 1 mm forward)              rad/s per cm
    K_head  dw / d(heading +0.1 deg)                        rad/s per deg
    K_prev  dw / d(previous w input +0.01 rad/s)            dimensionless (RL only; < 0 = the policy
            undoes its own last move, which on its own makes the command alternate)
Validation: the re-evaluated command must equal the logged one (reported per run: max |dw|).
Reference values: Lab 8 K_lat = -k2/l = -0.10 rad/s per cm; Lab 8 tuned -0.838.
Also: the response to odometry stalls, mean |dw| on the tick right after a stale tick (pose
then jumps by ~2 ticks of motion) divided by mean |dw| on the other moving ticks.
Run time: about 40 seconds.
Out: .cache/out/sensitivity_runs.csv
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
from tb3_tracking.controllers import LAB8_TUNED, PP_TUNED, lab8_point_offset, lab8_tuned  # noqa: E402
from tb3_tracking.reference import Reference  # noqa: E402

STRIDE = 2


def controller_fn(ckey, js, ref):
    """f(pose, t, prev_norm) -> (v, w), the node's own computation (track.py command())."""
    if ckey == "lab8":
        return lambda pose, t, prev: lab8_point_offset(pose, ref.sample(t)[0], 1.0, 1.0, C.L, w_max=2.0)
    if ckey == "lab8_tuned":
        k1, k2, pv = js["k1"], js["k2"], js["preview"]
        return lambda pose, t, prev: lab8_tuned(pose, ref.sample(t + pv)[0], k1, k2, C.L, w_max=2.0)
    if ckey in ("pp", "pp_tuned"):
        tau, kv, ldm = js["pp_tau"], js["pp_kv"], js.get("pp_ld_min") or PPC.LD_MIN
        return lambda pose, t, prev: PPC.pure_pursuit(pose, ref.sample(t, True)[0], ref.sample(t + tau, True)[0],
                                                      kv, w_max=2.0, ld_min=ldm)
    path = C.POLICY[ckey]
    layers = P.load(path)
    base = P.base_of(path)
    dv, dw = P.bounds(path)

    def f(pose, t, prev):
        bc = None
        if base == "lab8":
            bc = np.array(lab8_point_offset(pose, ref.sample(t)[0], 1.0, 1.0, C.L, w_max=2.0))
        elif base == "pp":
            bc = np.array(PPC.pure_pursuit(pose, ref.sample(t, True)[0], ref.sample(t + P.PP_TAU, True)[0], P.PP_KV,
                                           w_max=2.0))
        rows = np.array([ref.sample(t + k * C.DT)[0] for k in P.LOOKAHEAD])
        ob = P.observe(np.asarray(pose, float), rows, np.asarray(prev, float), base_cmd=bc)
        v, w = P.command(P.mlp(layers, ob), bc, dv=dv, dw=dw)
        return float(v), float(w)
    return f


rows = []
for folder, run_id, csv, js in C.all_runs():
    if folder == "gazebo":
        continue
    meta = C.classify(folder, run_id, js)
    ck = meta["ckey"]
    df = C.load_csv(csv)
    act = (df.t <= meta["ref_s"]).values
    stem = {"star_full": "star_full"}.get(meta["path"], meta["path"])
    ref = Reference(C.TRAJ / f"{stem}.npz", center_l=C.L if ("pp" in ck) else None)
    r0 = df.iloc[0]
    ref.set_origin((r0.x + C.L * math.cos(r0.theta), r0.y + C.L * math.sin(r0.theta), r0.theta))
    f = controller_fn(ck, js, ref)
    rl = ck.startswith("rl")
    idx = np.where(act)[0]
    idx = idx[(idx >= 1)][::STRIDE]
    rec, kl, kf, kh, kp = [], [], [], [], []
    for i in idx:
        r = df.iloc[i]
        prev = np.array([df.v_cmd.iloc[i - 1] / P.V_MAX, df.w_cmd.iloc[i - 1] / P.W_MAX])
        pose = (r.x, r.y, r.theta)
        v0, w0 = f(pose, r.t, prev)
        rec.append(abs(w0 - r.w_cmd))
        c, s = math.cos(r.theta), math.sin(r.theta)
        h = 0.001
        _, wl = f((r.x - s * h, r.y + c * h, r.theta), r.t, prev)
        _, wf = f((r.x + c * h, r.y + s * h, r.theta), r.t, prev)
        _, wh = f((r.x, r.y, r.theta + math.radians(0.1)), r.t, prev)
        kl.append((wl - w0) * 10)               # per cm
        kf.append((wf - w0) * 10)
        kh.append((wh - w0) * 10)               # per deg
        if rl:
            _, wp = f(pose, r.t, prev + np.array([0.0, 0.01 / P.W_MAX]))
            kp.append((wp - w0) / 0.01)
    # response to odometry stalls (all moving ticks of the active window)
    same = (np.diff(df.x.values) == 0) & (np.diff(df.y.values) == 0) & (np.diff(df.theta.values) == 0)
    moving = np.abs(df.v_cmd.values) > 0.02
    dwa = np.abs(np.diff(df.w_cmd.values))                     # dwa[k] = |w[k+1] - w[k]|
    after = np.zeros(len(df), bool)
    after[2:] = same[:-1] & ~same[1:]                          # pose stale at tick k-1, updated at tick k
    sel = np.zeros(len(df), bool)
    sel[1:] = act[1:] & moving[1:]
    # change of w between tick k-1 and k, for ticks k whose pose just caught up after a stall
    dw_k = np.concatenate([[np.nan], dwa])
    a_m = np.nanmean(dw_k[sel & after]) if (sel & after).sum() >= 5 else np.nan
    o_m = np.nanmean(dw_k[sel & ~after])
    kl, kf, kh = np.array(kl), np.array(kf), np.array(kh)
    rows.append(dict(run_id=run_id, env=meta["env"], speed=meta["speed"], path=meta["path"], ckey=ck,
                     n_eval=len(idx), replay_max_dw=float(np.max(rec)), replay_med_dw=float(np.median(rec)),
                     K_lat_med=float(np.median(kl)), K_lat_absmed=float(np.median(np.abs(kl))),
                     K_lat_p90=float(np.percentile(np.abs(kl), 90)),
                     K_fwd_absmed=float(np.median(np.abs(kf))), K_head_absmed=float(np.median(np.abs(kh))),
                     K_prev_med=float(np.median(kp)) if kp else np.nan,
                     K_prev_neg_share=float(np.mean(np.array(kp) < -0.5)) if kp else np.nan,
                     n_after_stall=int((sel & after).sum()), dw_after_stall=a_m, dw_other=o_m,
                     stall_ratio=a_m / o_m if o_m and not np.isnan(a_m) else np.nan))
    print(f"{run_id:48s} {ck:13s} replay max {np.max(rec):.4f}  K_lat {np.median(kl):7.3f}  "
          f"K_prev {rows[-1]['K_prev_med']:.3f}  stall ratio {rows[-1]['stall_ratio']:.2f}", flush=True)

S = pd.DataFrame(rows)
S.to_csv(C.OUT / "sensitivity_runs.csv", index=False, float_format="%.8g")
print("wrote", C.OUT / "sensitivity_runs.csv")
