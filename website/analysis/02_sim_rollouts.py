"""Closed-loop simulation of every controller that was driven on the real robot, on every shared
path, in the repo's own simulators (sim/tb3sim/sim.py), with the commands kept so the same
smoothness metrics as for the real logs can be computed.

Simulators (sim/tb3sim/sim.py; settings as in results/*.md):
    mujoco      MjxBurger(): MJX physics, velocity-servo wheels, wheel cap 6.9 rad/s; FRESH pose
                (the training model of every RL policy; controllers_compare.md, compare_ros_runs.py)
    ideal       Unicycle(): kinematic, wheel cap 6.9 rad/s, fresh pose
    delay50     DelayedUnicycle(delay=1, lag=0.025): 1 control step command delay, 25 ms wheel lag
                (tune_classical/tune_rl scoring sim, "delay 50 ms")
    reallike    DelayedUnicycle(delay=1, lag=0.18, wheel_max=0.19/0.033) (tune_classical.py:64-67)
    reallike_d2/_d3/_d4  the same with 2/3/4 steps (100/150/200 ms) of command delay (added here)
    gzlate      Gazebo-like stand-in described in sim/tune_rl.py:27-31 and paired_rollout: the 20 Hz
                controller runs twice per 0.1 s clock tick on the same pose (50 ms old) and the same
                reference time, the second command drives the robot for 0.1 s. On MjxBurger.
                (Re-implemented here for all controllers; tune_rl.paired_rollout calls a
                base_command signature that no longer exists in tb3sim.)

Controllers: lab8, pp, lab8_tuned, pp_tuned (results/tuned_classical.json numbers), and the RL
policies by version (common.POLICY; every file taken from git history at a fixed commit).
Every run starts with the tracked point on the path start, heading +x (as runners.run).
Run time: about 7 minutes on 4 CPU cores (MuJoCo and the Gazebo-like stand-in dominate).
Out: .cache/out/sim_metrics_all.csv and .cache/out/sim_cmds_all.npz (commands and poses per
simulator / controller / path).
    python -B 02_sim_rollouts.py [sims|all] [controllers] [tag]
"""
import sys

sys.dont_write_bytecode = True
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import common as C  # noqa: E402

sys.path.insert(0, str(C.SIM))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from tb3sim.controllers import PP_STEPS, PPC, base_command, lab8_point_offset  # noqa: E402
from tb3sim.rl import AHEAD, P, pad, center_refs, SETTLE  # noqa: E402
from tb3sim.sim import (DT_CTRL, WHEEL_R, DelayedUnicycle, MjxBurger, Unicycle,  # noqa: E402
                        metrics)

TUNED = json.loads((C.ROOT / "results/tuned_classical.json").read_text())
PATHS = ["eight", "sine", "spiral", "star", "star_round", "star_full",
         "sine_slow", "spiral_slow", "star_slow", "star_round_slow"]
CTRLS = ["lab8", "pp", "lab8_tuned", "pp_tuned"] + [k for k in C.ORDER if k.startswith("rl") and not k.endswith("_v5")]
NORM = jnp.array([P.V_MAX, P.W_MAX])


def sims():
    cap = C.REAL_WHEEL / WHEEL_R
    out = {"ideal": Unicycle(), "delay50": DelayedUnicycle(delay=1, lag=0.025),
           "reallike": DelayedUnicycle(delay=1, lag=0.18, wheel_max=cap)}
    for k in (2, 3, 4):
        out[f"reallike_d{k}"] = DelayedUnicycle(delay=k, lag=0.18, wheel_max=cap)
    mj = MjxBurger()
    out["mujoco"] = mj
    out["gzlate"] = mj
    return out


def at(tab, t, s):
    """table row at step t + s seconds (linear interpolation between control steps)."""
    T = tab.shape[0]
    x = jnp.clip(t + s / DT_CTRL, 0.0, T - 1.001)
    i = jnp.floor(x).astype(jnp.int32)
    f = x - i
    return (1 - f) * tab[i] + f * tab[i + 1]


def make_ctrl(key):
    """ctrl(pose_seen, t, prev_norm, ref, cen, layers) -> (v, w) as a [2] array."""
    if key == "lab8":
        def f(pose, t, prev, ref, cen, layers):
            return jnp.stack(lab8_point_offset(pose, ref[t], (1.0, 1.0, P.L_POINT), shift_ref=False, w_max=P.W_MAX))
    elif key == "pp":
        def f(pose, t, prev, ref, cen, layers):
            T = cen.shape[0]
            return jnp.stack(PPC.pure_pursuit(pose, cen[t], cen[jnp.minimum(t + PP_STEPS, T - 1)], P.PP_KV,
                                              w_max=P.W_MAX, xp=jnp))
    elif key == "lab8_tuned":
        g = TUNED["lab8"]

        def f(pose, t, prev, ref, cen, layers):
            r = at(ref, t, g["preview"])
            c, s = jnp.cos(pose[2]), jnp.sin(pose[2])
            ex, ey = r[0] - (pose[0] + P.L_POINT * c), r[1] - (pose[1] + P.L_POINT * s)
            v = c * r[2] + s * r[3] + g["k_fwd"] * (c * ex + s * ey)
            w = (-s * r[2] + c * r[3] + g["k_side"] * (-s * ex + c * ey)) / P.L_POINT
            return jnp.stack([jnp.clip(v, -P.V_MAX, P.V_MAX), jnp.clip(w, -P.W_MAX, P.W_MAX)])
    elif key == "pp_tuned":
        g = TUNED["pp"]

        def f(pose, t, prev, ref, cen, layers):
            return jnp.stack(PPC.pure_pursuit(pose, cen[t], at(cen, t, g["tau"]), g["kv"], w_max=P.W_MAX, xp=jnp,
                                              ld_min=g["ld_min"]))
    else:
        path = C.POLICY[key]
        base = P.base_of(path)
        dv, dw = P.bounds(path)

        def f(pose, t, prev, ref, cen, layers):
            T = ref.shape[0]
            bc = base_command(base, pose, ref[t], cen[t], cen[jnp.minimum(t + PP_STEPS, T - 1)])
            ob = P.observe(pose, ref[jnp.minimum(t + AHEAD, T - 1)], prev, xp=jnp, base_cmd=bc)
            return jnp.stack(P.command(P.mlp(layers, ob, xp=jnp), bc, xp=jnp, dv=dv, dw=dw))
    return f


def make_rollout(sim, ctrl, T, paired=False):
    """Jitted f(layers, refs [N,T,6], cens [N,T,6], init [N,3]) -> (true poses [N,T,3], cmds [N,T,2])."""
    if not paired:
        def run_one(layers, ref, cen, p0):
            def body(c, t):
                d, prev = c
                pose = sim.pose(d)
                u = ctrl(pose, t, prev, ref, cen, layers)
                return (sim.step(d, u[0], u[1]), u / NORM), (pose, u)
            _, (poses, cmds) = jax.lax.scan(body, (sim.init(p0), jnp.zeros(2)), jnp.arange(T))
            return poses, cmds
    else:
        def run_one(layers, ref, cen, p0):
            def body(c, k):
                d, prev, seen = c
                pose, t = sim.pose(d), 2 * k
                c1 = ctrl(seen, t, prev, ref, cen, layers)
                c2 = ctrl(seen, t, c1 / NORM, ref, cen, layers)
                d_mid = sim.step(d, c2[0], c2[1])
                d = sim.step(d_mid, c2[0], c2[1])
                return (d, c2 / NORM, sim.pose(d_mid)), (jnp.stack([pose, sim.pose(d_mid)]), jnp.stack([c1, c2]))
            d0 = sim.init(p0)
            _, (poses, cmds) = jax.lax.scan(body, (d0, jnp.zeros(2), sim.pose(d0)), jnp.arange(T // 2))
            return poses.reshape(-1, 3), cmds.reshape(-1, 2)
    return jax.jit(jax.vmap(run_one, in_axes=(None, 0, 0, 0)))


def main(only_sims=None, only_ctrls=None):
    trajs = [C.load_traj(p)[0].astype(np.float32) for p in PATHS]
    lens = np.array([len(t) for t in trajs])
    T = int(lens.max() + int(SETTLE / DT_CTRL)) + max(P.LOOKAHEAD)
    T += T % 2                                              # paired ticks need an even length
    refs = np.stack([pad(t, T) for t in trajs])
    cens = center_refs(refs, lens)
    init = jnp.tile(jnp.array([[-P.L_POINT, 0.0, 0.0]], jnp.float32), (len(PATHS), 1))
    S = sims()
    rows, store = [], {}
    for sname, sim in S.items():
        if only_sims and sname not in only_sims:
            continue
        for key in CTRLS:
            if only_ctrls and key not in only_ctrls:
                continue
            t0 = time.time()
            layers = None
            if key.startswith("rl"):
                layers = [tuple(map(jnp.asarray, wb)) for wb in P.load(C.POLICY[key])]
            f = make_rollout(sim, make_ctrl(key), T, paired=(sname == "gzlate"))
            poses, cmds = f(layers, jnp.asarray(refs), jnp.asarray(cens), init)
            m = metrics(jnp.asarray(refs), jnp.asarray(lens), poses, cmds, eval_offset=jnp.full(len(PATHS), P.L_POINT),
                        w_max=P.W_MAX)
            poses, cmds = np.asarray(poses), np.asarray(cmds)
            for i, p in enumerate(PATHS):
                n = lens[i]
                if sname == "gzlate":                       # applied = 2nd command of each pair, 10 Hz
                    ap = cmds[i, 1:n:2]
                    tt = np.arange(len(ap)) * 0.1
                    dtn = 0.1
                    jit_rows = float(np.mean(np.abs(np.diff(cmds[i, :n, 1]))))
                else:
                    ap = cmds[i, :n]
                    tt = np.arange(n) * DT_CTRL
                    dtn = DT_CTRL
                    jit_rows = float(np.mean(np.abs(np.diff(cmds[i, :n, 1]))))
                cm = C.command_metrics(tt, ap[:, 0], ap[:, 1], dtn)
                rows.append(dict(sim=sname, ckey=key, path=p, rms_cm=float(m["rms_err"][i]) * 100,
                                 max_cm=float(m["max_err"][i]) * 100, contour_cm=float(m["contour_rms"][i]) * 100,
                                 sat_pct=float(m["sat_frac"][i]) * 100, jit_rows=jit_rows, **cm))
                store[f"{sname}|{key}|{p}"] = cmds[i, :n].astype(np.float32)
                store[f"{sname}|{key}|{p}|pose"] = poses[i, :n].astype(np.float32)
            print(f"{sname:12s} {key:13s} {time.time() - t0:6.1f} s  mean rms "
                  f"{np.mean([r['rms_cm'] for r in rows[-len(PATHS):]]):.3f} cm", flush=True)
    return rows, store


if __name__ == "__main__":
    import pandas as pd
    only_s = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] != "all" else None
    only_c = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    tag = sys.argv[3] if len(sys.argv) > 3 else "all"
    rows, store = main(only_s, only_c)
    pd.DataFrame(rows).to_csv(C.OUT / f"sim_metrics_{tag}.csv", index=False, float_format="%.8g")
    np.savez_compressed(C.OUT / f"sim_cmds_{tag}.npz", **store)
    print("wrote", C.OUT / f"sim_metrics_{tag}.csv")
