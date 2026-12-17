"""How fast does the robot (as the controller sees it through odometry) respond to a command?
Fits, per run, a delay D + first-order lag tau + gain G model from the logged command to the
logged odometry, for the turn rate (w_cmd -> heading) and the speed (v_cmd -> distance).

Model (continuous time, simulated on a 10 ms grid with the command held between ticks):
    w_robot(t) = G * lowpass_tau(w_cmd(t - D)),   heading increments over 0.2 s windows
    v_robot(t) = G * lowpass_tau(v_cmd(t - D)),   distance along the heading over 0.2 s windows
              (speed fit only on windows where the model speed < 0.16 m/s, below the wheel cap)
Grid: D = 0..400 ms in 10 ms steps, tau in {0,10,25,50,75,100,150,200,250,300,400} ms; G by least
squares; the (D, tau) with the smallest residual wins. 0.2 s windows (4 ticks) average out the
single-tick odometry stalls (see stale_pct).

Calibration: the same fit on simulated runs whose true answer is known (.cache/out/sim_cmds_all.npz from 02_sim_rollouts.py):
    mujoco (fresh pose, servo ~25 ms)   -> expect D ~ 0, small tau
    reallike (1 step = 50 ms delay, 0.18 s lag) and reallike_d3 (150 ms, 0.18 s)
Gazebo logs: the applied 10 Hz command (2nd row of each pair) and the pose at each 0.1 s stamp.

What D means on the robot: time from the command leaving the controller to its effect being
visible in the pose the controller receives = cmd_vel transport + motor response + odometry
publication + transport back (whatever is not first-order-lag-like).
Run time: about 15 seconds.
Out: .cache/out/plant_id_runs.csv, .cache/out/plant_id_summary.csv
"""
import sys

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

SUB = 0.01
D_GRID = np.arange(0, 41) * SUB
TAU_GRID = np.array([0.0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4])
WIN = 0.2


def upsample(u, dt):
    """zero-order hold of a command sampled every dt onto the 10 ms grid"""
    k = int(round(dt / SUB))
    return np.repeat(u, k)


def lag_filter(u, tau):
    if tau <= 0:
        return u.copy()
    from scipy.signal import lfilter
    a = 1.0 - np.exp(-SUB / tau)                 # y[n] = y[n-1] + a (u[n] - y[n-1])
    return lfilter([a], [1.0, -(1.0 - a)], u)


def fit(cmd, meas_incr, dt, valid_fn=None):
    """cmd [n] sampled every dt; meas_incr [n-1]: measured increment between samples k and k+1
    (heading in rad, or distance in m). Returns dict(D, tau, G, r2, n)."""
    k = int(round(dt / SUB))
    up = upsample(cmd, dt)
    m = int(round(WIN / dt))                        # samples per window
    nwin = (len(meas_incr)) // m
    if nwin < 10:
        return None
    meas_w = meas_incr[:nwin * m].reshape(nwin, m).sum(1)
    best = None
    cache = {}
    for tau in TAU_GRID:
        y = lag_filter(up, tau)
        cs = np.concatenate([[0.0], np.cumsum(y) * SUB])          # integral on the 10 ms grid
        for D in D_GRID:
            sh = int(round(D / SUB))
            # integral of y(t - D) from t_j to t_j + WIN, for window starts t_j = j * WIN
            starts = np.arange(nwin) * m * k - sh
            ends = starts + m * k
            s0, e0 = np.clip(starts, 0, len(cs) - 1), np.clip(ends, 0, len(cs) - 1)
            pred = cs[e0] - cs[s0]
            ok = np.ones(nwin, bool) if valid_fn is None else valid_fn(pred / WIN)
            if ok.sum() < 10:
                continue
            p, q = pred[ok], meas_w[ok]
            G = float(np.dot(p, q) / max(np.dot(p, p), 1e-12))
            res = q - G * p
            sse = float(np.dot(res, res))
            if best is None or sse < best[0]:
                best = (sse, D, tau, G, float(1 - sse / max(np.dot(q - q.mean(), q - q.mean()), 1e-12)), int(ok.sum()))
    if best is None:
        return None
    return dict(D=best[1], tau=best[2], G=best[3], r2=best[4], nwin=best[5])


def headings_and_dist(x, y, th):
    dth = np.diff(np.unwrap(th))
    ds = np.cos(th[:-1]) * np.diff(x) + np.sin(th[:-1]) * np.diff(y)
    return dth, ds


def ident(t, x, y, th, v, w, dt):
    dth, ds = headings_and_dist(x, y, th)
    out = {}
    rw = fit(w, dth, dt)
    rv = fit(v, ds, dt, valid_fn=lambda s: (s > 0.02) & (s < 0.16))
    for name, r in (("w", rw), ("v", rv)):
        if r is None:
            continue
        for kk, vv in r.items():
            out[f"{name}_{kk}"] = vv
        out[f"{name}_Dtau"] = r["D"] + r["tau"]
        out[f"{name}_phase1hz_deg"] = float(np.degrees(2 * np.pi * 1.0 * r["D"] + np.arctan(2 * np.pi * 1.0 * r["tau"])))
    return out


def real_and_gazebo():
    rows = []
    for folder, run_id, csv, js in C.all_runs():
        meta = C.classify(folder, run_id, js)
        df = C.load_csv(csv)
        act = (df.t <= meta["ref_s"]).values
        gz = folder == "gazebo"
        ap = C.applied_commands(df[act], gz)
        dt = 0.1 if gz else C.DT
        r = ident(ap.t.values, ap.x.values, ap.y.values, ap.theta.values, ap.v_cmd.values, ap.w_cmd.values, dt)
        rows.append(dict(source=meta["env"], run_id=run_id, ckey=meta["ckey"], path=meta["path"],
                         w_std=float(ap.w_cmd.std()), **r))
    return pd.DataFrame(rows)


def simulated():
    d = np.load(C.OUT / "sim_cmds_all.npz")
    rows = []
    for key in d.files:
        if key.endswith("|pose"):
            continue
        sname, ck, path = key.split("|")
        if sname not in ("mujoco", "reallike", "reallike_d3", "delay50", "gzlate"):
            continue
        if ck not in ("lab8", "pp", "rl_lab8_op", "rl_pp_op", "lab8_tuned", "rl_lab8_smo"):
            continue
        cmd, pose = d[key], d[key + "|pose"]
        if sname == "gzlate":           # mimic the Gazebo logs: 10 Hz applied command, pose at each stamp
            cmd, pose, dt = cmd[1::2], pose[0::2], 0.1
        else:
            dt = C.DT
        n = min(len(cmd), len(pose))
        r = ident(np.arange(n) * dt, pose[:n, 0], pose[:n, 1], pose[:n, 2], cmd[:n, 0], cmd[:n, 1], dt)
        rows.append(dict(source="sim_" + sname, run_id=f"{sname}|{ck}|{path}", ckey=ck, path=path,
                         w_std=float(np.std(cmd[:n, 1])), **r))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    R = pd.concat([simulated(), real_and_gazebo()], ignore_index=True)
    R.to_csv(C.OUT / "plant_id_runs.csv", index=False, float_format="%.8g")
    # extra group: real runs (flat + uneven) that hardly saturate (a wheel commanded >= 0.19 m/s on < 10 % of
    # ticks; 01_run_metrics.py wheel019), where the fitted gain is not lowered by the wheel cap
    w019 = C.read_out("run_metrics.csv").set_index("run_id").wheel019
    uns = R[R.source.str.startswith("real") & (R.run_id.map(w019) < 10)].assign(source="real_unsaturated")
    alr = R[R.source.str.startswith("real")].assign(source="real_all")          # flat and uneven together
    R = pd.concat([R, uns, alr], ignore_index=True)
    q = R[(R.w_r2 > 0.8)]
    S = q.groupby("source").agg(n=("run_id", "size"),
                                w_D_med=("w_D", "median"), w_tau_med=("w_tau", "median"),
                                w_Dtau_med=("w_Dtau", "median"), w_Dtau_q1=("w_Dtau", lambda s: s.quantile(0.25)),
                                w_Dtau_q3=("w_Dtau", lambda s: s.quantile(0.75)),
                                w_phase1hz_med=("w_phase1hz_deg", "median"), w_G_med=("w_G", "median"),
                                w_r2_med=("w_r2", "median"))
    qv = R[(R.v_r2 > 0.8)].groupby("source").agg(nv=("run_id", "size"), v_D_med=("v_D", "median"),
                                                  v_tau_med=("v_tau", "median"), v_Dtau_med=("v_Dtau", "median"),
                                                  v_G_med=("v_G", "median"), v_r2_med=("v_r2", "median"))
    S = S.join(qv)
    S.to_csv(C.OUT / "plant_id_summary.csv", float_format="%.8g")
    pd.set_option("display.width", 250)
    print(S.round(3).to_string())
    base = ~R.source.isin(["real_unsaturated", "real_all"])
    print("runs with w fit r2 > 0.8:", int((~q.source.isin(["real_unsaturated", "real_all"])).sum()), "of", int(base.sum()))
