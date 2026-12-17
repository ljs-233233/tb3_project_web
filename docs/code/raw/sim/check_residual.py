"""Does adding the RL correction make the controller better? Head-to-head comparison.

Two pairs, each compared on the same paths in the same simulator (MuJoCo):
    Lab 8          vs  RL + Lab 8          (policies/rl_lab8.npz)
    pure pursuit   vs  RLPP: RL + pure pursuit (policies/rl_pp.npz)

"RL + X" means: controller X computes its command as usual, then a small trained
neural network adds a bounded correction (|dv| <= 0.05 m/s, |dw| <= 0.5 rad/s).
If the network learned something useful, the error should drop.

Test paths the policies never saw:
    the four shared trajectories (eight, star, sine, spiral)
    100 new random paths (20 each: figure-8, waypoint route, tight-corner route,
    sine, spiral). Seed 7000; training used seed 1000 and validation 5000.

Error = RMS distance between the point 0.10 m ahead of the robot and the reference.
Every controller is scored the same way, with the same speed limits.

Run:  cd ~/tb3_project/sim && source ../.venv-sim/bin/activate && python check_residual.py
Out:  results/residual_check.md   (~5 min)
"""
import json
import time

import mujoco            # the regular (CPU) MuJoCo simulator, used in part 2
import numpy as np       # arrays and math

# Our own project code (see each file for details):
from tb3sim.rl import P, make_bank                             # P = the policy code shared with the ROS node;
                                                               # make_bank = makes random paths
from tb3sim.runners import Batch, run                          # run any controller on many paths at once (GPU)
from tb3sim.sim import XML, MjxBurger                          # the MuJoCo Burger robot
from tb3sim.trajectories import ROOT, SHARED, TRAJ_DIR, load   # the four shared trajectories
from tb3_tracking import pure_pursuit as PPC                   # the ROS node's pure pursuit
from tb3_tracking.controllers import lab8_point_offset         # the ROS node's Lab 8 controller
from tb3_tracking.reference import Reference                   # the ROS node's trajectory reader

# The two head-to-head pairs: (base controller, the same controller + RL correction, title)
PAIRS = [("lab8", "rl_lab8", "Lab 8 vs RL + Lab 8"),
         ("pp", "rl_pp", "Pure pursuit vs RLPP (RL + pure pursuit)")]
NAME = {"lab8": "Lab 8", "rl_lab8": "RL + Lab 8", "pp": "pure pursuit", "rl_pp": "RLPP"}

# The five kinds of random paths in the held-out set, 20 of each.
FAMILIES = ("figure8", "random", "tight", "sine", "spiral")
N_PER = 20
t0 = time.time()          # stopwatch, to print how long each part takes

# ======================================================================
# Part 1: run every controller on every test path (MuJoCo, on the GPU)
# ======================================================================
names = list(SHARED)                                  # ["eight", "star", "sine", "spiral"]
shared = Batch([load(n) for n in names])              # load the four files and pad them to one length

# 100 new random paths. The seed (7000) differs from training (1000) and
# validation (5000), so the policies have never seen these paths.
refs, lens = make_bank(n_per_family=N_PER, seed=7000, t_max=60.0)
heldout = Batch([refs[i, :lens[i]] for i in range(len(lens))])   # cut each path to its real length
fam = np.repeat(FAMILIES, N_PER)        # family name of each of the 100 paths, in order

sim = MjxBurger()                       # full-physics Burger (wheels, motors, contact)
# res[(test set, controller)] = metrics, each a list with one number per path (meters):
#   rms_err = RMS error over the run, max_err = worst moment
res = {}
for setname, batch in (("shared", shared), ("heldout", heldout)):
    for base, resid, _ in PAIRS:
        for c in (base, resid):
            m = run(sim, c, batch)[0]               # default gains for the base controllers
            res[(setname, c)] = {k: m[k][0] for k in ("rms_err", "max_err")}
    print(f"{setname}: done ({time.time() - t0:.0f} s)", flush=True)


# ======================================================================
# Part 2: how big are the RL corrections?
# ======================================================================
# The RL policy outputs v = v_base + dv, w = w_base + dw, with |dv| <= DV and |dw| <= DW.
# If the corrections were always ~0, the RL part would not be doing anything.
# Here we drive the robot step by step, exactly like the ROS node does, and record
# the size of every correction.
def residual_usage(resid):
    """Returns {trajectory: (mean |dv|/DV, mean |dw|/DW, % steps with a correction at >= 90% of its limit)}."""
    pol = P.Policy(ROOT / "policies" / f"{resid}.npz")       # load the trained network from its file
    model = mujoco.MjModel.from_xml_path(str(XML))          # load the Burger robot model
    n_sub = int(round(P.DT / model.opt.timestep))           # physics steps per control step (0.05 s / 0.005 s = 10)
    out = {}
    for n in names:
        ref = Reference(TRAJ_DIR / f"{n}.npz", center_l=P.L_POINT)   # the trajectory, read the way the node reads it
        data = mujoco.MjData(model)                         # fresh simulation state
        data.qpos[0] = -P.L_POINT                           # start 0.10 m back, so the tracked point starts on the path
        mujoco.mj_forward(model, data)
        pol.reset()                                         # forget the previous run's last command
        dv, dw = [], []                                     # the corrections, one per control step
        for i in range(int(ref.duration / P.DT) + 1):       # one loop = one 0.05 s control step
            t = i * P.DT
            # robot pose (x, y, heading): heading comes from the orientation quaternion q
            q = data.qpos[3:7]
            pose = (data.qpos[0], data.qpos[1],
                    np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
            r = ref.sample(t)[0]                            # where the tracked point should be now
            # b = the base controller's command (v, w) on its own
            if pol.base == "lab8":
                b = lab8_point_offset(pose, r, 1.0, 1.0, P.L_POINT, shift_ref=False, w_max=P.W_MAX)
            else:   # pure pursuit aims at a point on the path tau seconds ahead
                b = PPC.pure_pursuit(pose, ref.sample(t, center=True)[0], ref.sample(t + P.PP_TAU, center=True)[0],
                                     P.PP_KV, w_max=P.W_MAX)
            # the policy sees the path up to 1 s ahead and the base command, and returns base + correction
            v, w = pol(pose, [ref.sample(t + k * P.DT)[0] for k in P.LOOKAHEAD], b)
            # correction as a fraction of its limit (1.0 = using the full allowed correction)
            dv.append((v - b[0]) / P.DV)
            dw.append((w - b[1]) / P.DW)
            # turn (v, w) into left/right wheel speeds (wheel radius 0.033 m, half track 0.08 m) and step physics
            data.ctrl[:] = [(v - w * 0.08) / 0.033, (v + w * 0.08) / 0.033]
            for _ in range(n_sub):
                mujoco.mj_step(model, data)
        dv, dw = np.abs(dv), np.abs(dw)
        out[n] = (dv.mean(), dw.mean(), 100 * np.mean((dv >= 0.9) | (dw >= 0.9)))
    return out


usage = {resid: residual_usage(resid) for _, resid, _ in PAIRS}
print(f"correction sizes done ({time.time() - t0:.0f} s)", flush=True)


# ======================================================================
# Part 3: write the report (results/residual_check.md)
# ======================================================================
def cm(x):
    """Average of a list of errors in meters, as text in centimeters (e.g. '0.30')."""
    return f"{100 * np.mean(x):.2f}"


def change(a, b):
    """How much lower b is than a, as text (e.g. '-72%' = the error dropped by 72%)."""
    return f"{100 * (np.mean(b) / np.mean(a) - 1):+.0f}%"


L = ["# Does the RL correction help? Head-to-head in MuJoCo", "",
     "RMS error of the point 0.10 m ahead of the robot (cm). Each pair runs on the same paths in the "
     "same simulator (MuJoCo), with the same limits. None of these paths were used for training. "
     "Wins = % of paths where the RL version has the lower error. Made by `sim/check_residual.py`.", ""]
for base, resid, title in PAIRS:
    a, b = NAME[base], NAME[resid]
    # Table 1: the four shared trajectories, one row each
    L += [f"## {title}", "", "**The four shared trajectories**", "",
          f"| trajectory | {a} | {b} | change | {a} worst moment | {b} worst moment |", "|---|---|---|---|---|---|"]
    for j, n in enumerate(names):
        ra, rb = res[("shared", base)], res[("shared", resid)]
        L.append(f"| {n} | {cm(ra['rms_err'][j])} | **{cm(rb['rms_err'][j])}** | "
                 f"{change(ra['rms_err'][j], rb['rms_err'][j])} | {cm(ra['max_err'][j])} | {cm(rb['max_err'][j])} |")
    ra, rb = res[("shared", base)]["rms_err"], res[("shared", resid)]["rms_err"]
    L.append(f"| **average** | {cm(ra)} | **{cm(rb)}** | {change(ra, rb)} | | |")
    # Table 2: the 100 random paths, grouped by kind of path.
    # "wins" compares path by path, so one easy or hard path cannot hide the result.
    L += ["", "**100 new random paths, by kind of path (20 each)**", "",
          f"| kind of path | {a} | {b} | change | wins |", "|---|---|---|---|---|"]
    ha, hb = res[("heldout", base)]["rms_err"], res[("heldout", resid)]["rms_err"]
    for f in FAMILIES:
        s = fam == f
        L.append(f"| {f} | {cm(ha[s])} | **{cm(hb[s])}** | {change(ha[s], hb[s])} | {100 * np.mean(hb[s] < ha[s]):.0f}% |")
    L.append(f"| **all 100** | {cm(ha)} | **{cm(hb)}** | {change(ha, hb)} | {100 * np.mean(hb < ha):.0f}% |")
    # Table 3: the correction sizes from part 2
    L += ["", f"**How hard the RL correction works** (along the shared trajectories): average size of the "
          f"correction as a fraction of its limit (|dv| ≤ {P.DV} m/s, |dw| ≤ {P.DW} rad/s), and % of steps "
          "where it is at ≥ 90% of its limit.", "",
          "| trajectory | dv / limit | dw / limit | steps near limit |", "|---|---|---|---|"]
    L += [f"| {n} | {x:.2f} | {y:.2f} | {z:.0f}% |" for n, (x, y, z) in usage[resid].items()]
    L.append("")
L.append(f"Run time {time.time() - t0:.0f} s.")
(ROOT / "results" / "residual_check.md").write_text("\n".join(L) + "\n")
# also save every per-path number, in case we want to plot or re-analyze them later
json.dump({f"{s}|{c}": {k: [float(x) for x in v] for k, v in m.items()} for (s, c), m in res.items()},
          open(ROOT / "runs" / "residual_check.json", "w"))
print("\n".join(L))
