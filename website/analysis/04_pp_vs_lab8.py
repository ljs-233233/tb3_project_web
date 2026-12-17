"""Why did Lab 8 beat pure pursuit? Error decomposition of the tracked point's error.

For every Lab 8 / pure pursuit run (real robot, Gazebo logs, and the simulations of
02_sim_rollouts.py), at each instant t (t <= reference duration):
    e(t)       = p(t) - p_d(t): tracked point (0.10 m ahead of the axle) minus the reference point
    along(t)   = e . (cos th_d, sin th_d)   + = ahead of the reference, - = behind (timing lag)
    cross(t)   = e . (-sin th_d, cos th_d)  + = left of the reference direction
    contour(t) = distance from p(t) to the nearest point of the reference path within +-3 s of t
                 (path-shape error; it ignores being early or late; = sim.metrics contour_rms idea)
    dt_near(t) = time of that nearest path point minus t (s; - = behind schedule)
Per run: RMS of each, mean along (bias), share of the squared error that is along-track.
Corners (all star paths): bands where |thetadot_d| > 0.5 rad/s (fig_real.py corner_bands). Per
corner: peak error and peak contour error from 0.5 s before the band to 3 s after it, and
whether the point is inside the turn (cross error on the turn side) at the peak.
Pure pursuit internals (real runs): the node's pure_pursuit() re-run on the logged poses with
the center reference rebuilt from the trajectory file (tb3_tracking.reference.Reference), to get
the lookahead distance L_d, the share of steps where the curvature rule |v| <= w_max/|kappa|
lowers the speed, and the share of steps driving backwards; checked against the logged commands.
Simulated runs: .cache/out/sim_cmds_all.npz (02_sim_rollouts.py) and, for the log-identified model,
.cache/out/sim_cmds_identified.npz (07_identified_model.py).
Run time: about 20 seconds.
Out: .cache/out/decomp_runs.csv, decomp_corners.csv, pp_internals.csv, decomp_runs_identified.csv,
     decomp_corners_identified.csv
"""
import sys

sys.dont_write_bytecode = True
import math  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

sys.path.insert(0, str(C.PKG))
from tb3_tracking import pure_pursuit as PPC  # noqa: E402
from tb3_tracking.reference import Reference  # noqa: E402

WIN_S = 3.0


def decompose(t, px, py, xd, yd, thd, path_t, path_xy):
    """per-instant along / cross / contour / dt_near. path_t, path_xy: the reference path
    (0.05 s samples) in the same frame as (px, py)."""
    ex, ey = px - xd, py - yd
    c, s = np.cos(thd), np.sin(thd)
    along = c * ex + s * ey
    cross = -s * ex + c * ey
    contour = np.empty(len(t))
    dtn = np.empty(len(t))
    seg_a, seg_b = path_xy[:-1], path_xy[1:]
    seg_d = seg_b - seg_a
    seg_l2 = np.maximum((seg_d ** 2).sum(1), 1e-12)
    for i, ti in enumerate(t):
        k = (path_t[:-1] >= ti - WIN_S) & (path_t[:-1] <= ti + WIN_S)
        a, d, l2, tt = seg_a[k], seg_d[k], seg_l2[k], path_t[:-1][k]
        q = np.array([px[i], py[i]])
        u = np.clip(((q - a) * d).sum(1) / l2, 0, 1)
        proj = a + u[:, None] * d
        dist = np.hypot(*(proj - q).T)
        j = np.argmin(dist)
        contour[i] = dist[j]
        dtn[i] = tt[j] + u[j] * C.DT - ti
    return along, cross, contour, dtn


def summarize(along, cross, contour, dtn, err):
    tot = C.rms(err)
    return dict(rms_cm=tot * 100, along_rms_cm=C.rms(along) * 100, cross_rms_cm=C.rms(cross) * 100,
                along_mean_cm=float(np.mean(along)) * 100, contour_rms_cm=C.rms(contour) * 100,
                along_share=float(np.mean(along ** 2) / max(np.mean(err ** 2), 1e-12)),
                dt_near_mean_s=float(np.mean(dtn)), dt_near_med_s=float(np.median(dtn)),
                contour_over_rms=C.rms(contour) / max(tot, 1e-12))


def corner_bands(t, thd, thr=0.5):
    m = np.abs(thd) > thr
    out, st = [], None
    for i, on in enumerate(m):
        if on and st is None:
            st = i
        if not on and st is not None:
            out.append((st, i - 1))
            st = None
    if st is not None:
        out.append((st, len(m) - 1))
    return out


def corners(t, err, contour, cross, thd, dt):
    rows = []
    for k, (a, b) in enumerate(corner_bands(t, thd)):
        turn = np.sign(np.mean(thd[a:b + 1]))
        lo, hi = max(0, a - int(0.5 / dt)), min(len(t) - 1, b + int(3.0 / dt))
        j = lo + int(np.argmax(err[lo:hi + 1]))
        jc = lo + int(np.argmax(contour[lo:hi + 1]))
        rows.append(dict(corner=k, t_start=t[a], t_end=t[b], turn=int(turn), peak_err_cm=err[j] * 100,
                         t_peak_after_end_s=t[j] - t[b], peak_contour_cm=contour[jc] * 100,
                         inside_at_peak=bool(np.sign(cross[jc]) == turn),
                         inside_share=float(np.mean(np.sign(cross[lo:hi + 1]) == turn))))
    return rows


def path_frame_of_log(df):
    """reference path (0.05 s grid) in the log's odom frame: the logged x_d, y_d already are."""
    return df.t.values, np.column_stack([df.x_d.values, df.y_d.values])


def do_logs():
    runs, cors, ppi = [], [], []
    for folder, run_id, csv, js in C.all_runs():
        meta = C.classify(folder, run_id, js)
        if meta["ckey"] not in ("lab8", "pp", "lab8_tuned", "pp_tuned"):
            continue
        df = C.load_csv(csv)
        act = (df.t <= meta["ref_s"]).values
        gz = folder == "gazebo"
        d = C.applied_commands(df[act], gz)          # one row per stamp (Gazebo duplicates removed)
        dt = 0.1 if gz else C.DT
        # reference path: from the trajectory file, placed like the node does (first row = origin)
        traj = meta["path"] if meta["path"] != "star_full" else "star_full"
        stem = {"eight": "eight", "star_full": "star_full"}.get(traj, traj)
        ref = Reference(C.TRAJ / f"{stem}.npz", center_l=C.L if meta["ckey"].startswith("pp") else None)
        r0 = df.iloc[0]
        ref.set_origin((r0.x + C.L * math.cos(r0.theta), r0.y + C.L * math.sin(r0.theta), r0.theta))
        recon = np.max(np.hypot(*(np.array([ref.sample(tt)[0][:2] for tt in d.t.values]) -
                                  d[["x_d", "y_d"]].values).T))
        pt = np.arange(len(ref.world)) * ref.dt
        along, cross, contour, dtn = decompose(d.t.values, d.px.values, d.py.values, d.x_d.values, d.y_d.values,
                                               d.theta_d.values, pt, ref.world[:, :2])
        s = summarize(along, cross, contour, dtn, d.err.values)
        runs.append(dict(source=meta["env"], speed=meta["speed"], run_id=run_id, ckey=meta["ckey"],
                         path=meta["path"], floor_uncertain=meta["floor_uncertain"], ref_recon_max_m=recon, **s))
        if meta["shape"] == "star":
            for c in corners(d.t.values, d.err.values, contour, cross, d.thetadot_d.values, dt):
                cors.append(dict(source=meta["env"], run_id=run_id, ckey=meta["ckey"], path=meta["path"], **c))
        if meta["ckey"] in ("pp", "pp_tuned") and not gz:
            tau, kv, ldm = js["pp_tau"], js["pp_kv"], js.get("pp_ld_min") or PPC.LD_MIN
            vv, ww, Ld, lim, ahead_ = [], [], [], [], []
            for _, row in d.iterrows():
                pose = (row.x, row.y, row.theta)
                cn = ref.sample(row.t, center=True)[0]
                ca = ref.sample(row.t + tau, center=True)[0]
                v, w = PPC.pure_pursuit(pose, cn, ca, kv, w_max=2.0, ld_min=ldm)
                c_, s_ = math.cos(row.theta), math.sin(row.theta)
                dx, dy = ca[0] - row.x, ca[1] - row.y
                xb, yb = c_ * dx + s_ * dy, -s_ * dx + c_ * dy
                kap = 2 * yb / max(xb * xb + yb * yb, ldm ** 2)
                v_ref = math.cos(cn[4]) * cn[2] + math.sin(cn[4]) * cn[3]
                a = c_ * (cn[0] - row.x) + s_ * (cn[1] - row.y)
                v0 = float(np.clip(v_ref + kv * a, -0.22, 0.22))
                vv.append(v), ww.append(w), Ld.append(math.hypot(xb, yb)), ahead_.append(a)
                lim.append(abs(v0) > 2.0 / max(abs(kap), 1e-6) + 1e-9)
            vv, ww = np.array(vv), np.array(ww)
            ppi.append(dict(run_id=run_id, ckey=meta["ckey"], path=meta["path"], source=meta["env"],
                            replay_max_dv=float(np.max(np.abs(vv - d.v_cmd.values))),
                            replay_max_dw=float(np.max(np.abs(ww - d.w_cmd.values))),
                            Ld_med_cm=float(np.median(Ld)) * 100, Ld_p90_cm=float(np.percentile(Ld, 90)) * 100,
                            kappa_limited_pct=float(np.mean(lim)) * 100,
                            backwards_pct=float(np.mean(d.v_cmd.values < -1e-3)) * 100,
                            center_ref_backwards_pct=float(np.mean(
                                [(math.cos(ref.sample(tt, True)[0][4]) * ref.sample(tt, True)[0][2] +
                                  math.sin(ref.sample(tt, True)[0][4]) * ref.sample(tt, True)[0][3]) < -1e-3
                                 for tt in d.t.values])) * 100,
                            behind_mean_cm=float(np.mean(ahead_)) * 100))
    return pd.DataFrame(runs), pd.DataFrame(cors), pd.DataFrame(ppi)


def do_sims(npz=C.OUT / "sim_cmds_all.npz", sims=("ideal", "mujoco", "reallike", "gzlate", "delay50")):
    d = np.load(npz)
    runs, cors = [], []
    for key in d.files:
        if key.endswith("|pose"):
            continue
        sname, ck, path = key.split("|")
        if sname not in sims or ck not in ("lab8", "pp", "lab8_tuned", "pp_tuned", "rl_lab8_smo", "rl_pp_smo",
                                           "rl_lab8_op", "rl_pp_op"):
            continue
        ref, _ = C.load_traj(path)
        n = len(ref)
        pose = d[key + "|pose"][:n].astype(float)
        if sname == "gzlate":                 # poses stored 2 per 0.1 s tick (true pose at t and t + 50 ms)
            pass
        t = np.arange(n) * C.DT
        px, py = pose[:, 0] + C.L * np.cos(pose[:, 2]), pose[:, 1] + C.L * np.sin(pose[:, 2])
        err = np.hypot(px - ref[:, 0], py - ref[:, 1])
        along, cross, contour, dtn = decompose(t, px, py, ref[:, 0], ref[:, 1], ref[:, 4], t, ref[:, :2])
        s = summarize(along, cross, contour, dtn, err)
        runs.append(dict(source="sim_" + sname, speed="slow" if path.endswith("_slow") else "nominal",
                         run_id=key, ckey=ck, path=path, **s))
        if path.startswith("star"):
            for c in corners(t, err, contour, cross, ref[:, 5], C.DT):
                cors.append(dict(source="sim_" + sname, run_id=key, ckey=ck, path=path, **c))
    return pd.DataFrame(runs), pd.DataFrame(cors)


if __name__ == "__main__":
    R1, K1, PPI = do_logs()
    assert R1.ref_recon_max_m.max() < 1e-3, R1.ref_recon_max_m.max()
    parts = [R1]
    kparts = [K1]
    if (C.OUT / "sim_cmds_all.npz").exists():
        R2, K2 = do_sims()
        parts.append(R2)
        kparts.append(K2)
    R = pd.concat(parts, ignore_index=True)
    K = pd.concat(kparts, ignore_index=True)
    R.to_csv(C.OUT / "decomp_runs.csv", index=False, float_format="%.8g")
    K.to_csv(C.OUT / "decomp_corners.csv", index=False, float_format="%.8g")
    PPI.to_csv(C.OUT / "pp_internals.csv", index=False, float_format="%.8g")
    if (C.OUT / "sim_cmds_identified.npz").exists():           # the log-identified plant (07)
        R3, K3 = do_sims(npz=C.OUT / "sim_cmds_identified.npz", sims=("identified",))
        R3.to_csv(C.OUT / "decomp_runs_identified.csv", index=False, float_format="%.8g")
        K3.to_csv(C.OUT / "decomp_corners_identified.csv", index=False, float_format="%.8g")
    print("max reference reconstruction error (m):", R1.ref_recon_max_m.max())
    print("pp replay max |dv|, |dw|:", PPI.replay_max_dv.max(), PPI.replay_max_dw.max())
    pd.set_option("display.width", 250)
    print(R.groupby(["source", "speed", "ckey"])[["rms_cm", "along_rms_cm", "cross_rms_cm", "along_mean_cm",
                                                  "contour_rms_cm", "along_share", "dt_near_mean_s"]]
          .median().round(3).to_string())
