"""Which policy file did each logged RL run use? Offline replay of every RL run (read-only check).

For every run whose controller starts with 'rl' (101 real + 12 Gazebo), each control step's
policy observation is rebuilt from the log (pose, time, reference placed at the run's start pose,
base controller command, previous logged command) with the ROS node's own modules
(ros2_ws/src/tb3_tracking: rl_policy, controllers, pure_pursuit, reference), pushed through every
historical policy file of the right base (common.POLICY_SPECS, taken from git at fixed commits),
and the predicted (v, w) is compared with the logged v_cmd, w_cmd. The log rounds to 1e-5, so the
right file reproduces the commands to ~1e-4; a wrong file is off by 1e-2 or more on many steps.
The best file must be the version the run label says (style.controller_meta + RETRAIN_CUTOFF:
rl_lab8 / rl_pp logged before 2026-12-09 12:34 = v1, after = the Dec 9 retrain); asserted.
Version-2 (terrain) candidates get the logged IMU gravity and zero odometry twist (approximate;
they never win).
Run time: about 30 seconds.
Out: .cache/out/policy_replay.csv (one row per RL run)
"""
import sys

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

sys.path.insert(0, str(C.PKG))
from tb3_tracking import rl_policy as RP  # noqa: E402
from tb3_tracking.controllers import lab8_point_offset  # noqa: E402
from tb3_tracking import pure_pursuit as PPm  # noqa: E402
from tb3_tracking.reference import Reference  # noqa: E402

CANDS = {"none": ["rl_pure"],
         "lab8": ["rl_lab8_v1", "rl_lab8_v2", "rl_lab8_op", "rl_lab8_smo", "rl_lab8_dec9", "rl_lab8_v5"],
         "pp": ["rl_pp_v1", "rl_pp_op", "rl_pp_smo", "rl_pp_dec9", "rl_pp_v5"]}
POL = {}
for base, names in CANDS.items():
    for n in names:
        f = C.POLICY[n]
        POL[n] = dict(layers=RP.load(f), base=RP.base_of(f), bounds=RP.bounds(f), version=RP.obs_version(f))
        assert POL[n]["base"] == base, (n, POL[n]["base"])


def controller_base(c):
    if c == "rl":
        return "none"
    return "lab8" if c.startswith("rl_lab8") else "pp"


out = []
for folder, run_id, csv, js in C.all_runs():
    c = js["controller"]
    if not c.startswith("rl"):
        continue
    meta = C.classify(folder, run_id, js)
    base = controller_base(c)
    a = pd.read_csv(csv)
    ref = Reference(C.traj_file_of(meta["path"]), center_l=0.1 if base == "pp" else None)
    x0, y0, th0 = a.x.iloc[0], a.y.iloc[0], a.theta.iloc[0]
    ref.set_origin((x0 + 0.1 * np.cos(th0), y0 + 0.1 * np.sin(th0), th0))
    n = len(a)
    obs_v1 = []
    refdev = 0.0
    bases = []
    for i in range(n):
        t = a.t.iloc[i]
        pose = (a.x.iloc[i], a.y.iloc[i], a.theta.iloc[i])
        r, _ = ref.sample(t)
        refdev = max(refdev, abs(r[0] - a.x_d.iloc[i]), abs(r[1] - a.y_d.iloc[i]))
        if base == "lab8":
            bc = lab8_point_offset(pose, r, 1.0, 1.0, 0.1, w_max=2.0)
        elif base == "pp":
            c_now = ref.sample(t, center=True)[0]
            c_ahead = ref.sample(t + 0.4, center=True)[0]
            bc = PPm.pure_pursuit(pose, c_now, c_ahead, 4.0, w_max=2.0, ld_min=0.05)
        else:
            bc = None
        bases.append(bc if bc is not None else (np.nan, np.nan))
        rows = np.array([ref.sample(t + k * RP.DT)[0] for k in RP.LOOKAHEAD])
        prev = np.zeros(2) if i == 0 else np.array([a.v_cmd.iloc[i - 1] / RP.V_MAX, a.w_cmd.iloc[i - 1] / RP.W_MAX])
        o = RP.observe(np.asarray(pose, float), rows, prev,
                       base_cmd=None if bc is None else np.asarray(bc, float))
        obs_v1.append(o)
    obs_v1 = np.array(obs_v1)
    bases = np.array(bases, float)
    # version-2 extras (approximate: g_up and the odom twist are not logged)
    if "g_fwd" in a:
        gf, gl = a.g_fwd.values, a.g_left.values
    else:
        gf = gl = np.zeros(n)
    extra2 = np.stack([np.clip(5 * gf, -5, 5), np.clip(5 * gl, -5, 5), np.zeros(n), np.zeros(n)], 1)
    logged = np.stack([a.v_cmd.values, a.w_cmd.values], 1)
    res = {}
    for name in CANDS[base]:
        P = POL[name]
        obs = obs_v1 if P["version"] == 1 else np.concatenate([obs_v1, extra2], 1)
        act = RP.mlp(P["layers"], obs)
        act = np.clip(act, -1, 1)
        if base == "none":
            pred = np.stack([RP.V_MAX * act[:, 0], RP.W_MAX * act[:, 1]], 1)
        else:
            dv, dw = P["bounds"]
            pred = np.stack([np.clip(bases[:, 0] + dv * act[:, 0], -RP.V_MAX, RP.V_MAX),
                             np.clip(bases[:, 1] + dw * act[:, 1], -RP.W_MAX, RP.W_MAX)], 1)
        d = np.abs(pred - logged)
        res[name] = (float(np.sqrt(np.mean(d.max(1) ** 2))), float(d.max()), float(np.mean(d.max(1) > 5e-3) * 100))
    order = sorted(res, key=lambda k: res[k][0])
    best, second = order[0], (order[1] if len(order) > 1 else "")
    out.append(dict(folder=folder, run_id=run_id, controller=c, ckey=meta["ckey"],
                    policy_logged=js["policy"].rsplit("/", 1)[-1] if js.get("policy") else "",
                    ref_reproduced_max_m=refdev, n_steps=n, best=best, best_blob=C.policy_blob(best)[:7],
                    best_rms=res[best][0], best_max=res[best][1], best_pct_off=res[best][2], second=second,
                    second_rms=res[second][0] if second else np.nan,
                    second_pct_off=res[second][2] if second else np.nan,
                    **{f"rms_{k}": v[0] for k, v in res.items()}, **{f"pctoff_{k}": v[2] for k, v in res.items()}))
    print(f"{folder:12s} {run_id:45s} {c:12s} best={best:13s} rms={res[best][0]:.1e} max={res[best][1]:.1e} "
          f"| 2nd={second} rms={res[second][0] if second else 0:.1e} off={res[second][2] if second else 0:.1f}%",
          flush=True)

O = pd.DataFrame(out)
O.to_csv(C.OUT / "policy_replay.csv", index=False, float_format="%.8g")
assert len(O) == 113, len(O)
assert (O.best == O.ckey).all(), O[O.best != O.ckey][["run_id", "ckey", "best"]]
assert O.ref_reproduced_max_m.max() < 1e-3
print(f"wrote {C.OUT / 'policy_replay.csv'}: {len(O)} RL runs; for every run the file named by its label reproduces "
      f"the logged commands best (max |diff| {O.best_max.max():.1e}; runner-up off by > 5e-3 on at least "
      f"{O.second_pct_off.min():.0f}% of steps)")
