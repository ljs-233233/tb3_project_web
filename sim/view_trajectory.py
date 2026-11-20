"""Watch the Burger follow a reference trajectory in the MuJoCo viewer.

    cd ~/tb3_project/sim && source ../.venv-sim/bin/activate
    python view_trajectory.py figure8_004                         # Lab 8 code (k=1, l=0.10)
    python view_trajectory.py figure8_004 --controller lab8_shift # center-tracking (k=2, l=0.05)
    python view_trajectory.py limits_001 --speed 3                # 3x faster playback

Blue line  = reference path (from ~/tb3_project/trajectories/<name>.npz)
Red line   = where the robot center actually went
Green ball = where the reference is right now
Runs plain MuJoCo on the CPU with the same burger.xml and the same controller
code as the ROS node, at real time (or --speed x). Close the window to quit.
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "tb3_tracking"))
from tb3_tracking.controllers import lab8_point_offset  # noqa: E402
from tb3sim.sim import DT_CTRL, HALF_TRACK, WHEEL_R, XML  # noqa: E402

DEFAULTS = {"lab8": (1.0, 0.10), "lab8_shift": (2.0, 0.05)}

p = argparse.ArgumentParser()
p.add_argument("trajectory", help="name in ~/tb3_project/trajectories, e.g. figure8_004")
p.add_argument("--controller", choices=DEFAULTS, default="lab8")
p.add_argument("--k", type=float, help="gain k1 = k2 (default: 1.0 for lab8, 2.0 for lab8_shift)")
p.add_argument("--l", type=float, help="offset l in m (default: 0.10 for lab8, 0.05 for lab8_shift)")
p.add_argument("--w-max", type=float, default=2.0)
p.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
p.add_argument("--no-viewer", action="store_true", help="just simulate and print the error")
p.add_argument("--no-hold", action="store_true", help="close the window when the run ends")
args = p.parse_args()

k = args.k if args.k is not None else DEFAULTS[args.controller][0]
l = args.l if args.l is not None else DEFAULTS[args.controller][1]
shift = args.controller == "lab8_shift"
ref = np.load(ROOT / "trajectories" / f"{args.trajectory}.npz")["ref"].astype(float)
L = len(ref)
T = L + int(3.0 / DT_CTRL)                       # 3 s to settle at the end

model = mujoco.MjModel.from_xml_path(str(XML))
data = mujoco.MjData(model)
data.qpos[0] = 0.0 if shift else -l              # lab8: the offset point starts on the path
mujoco.mj_forward(model, data)
n_sub = int(round(DT_CTRL / model.opt.timestep))


def pose():
    q = data.qpos[3:7]
    return data.qpos[0], data.qpos[1], np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def ref_at(i):
    if i < L:
        return ref[i]
    r = ref[-1].copy()
    r[[2, 3, 5]] = 0.0
    return r


def add_capsule(scn, p0, p1, rgba, width):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                        np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                         np.array([p0[0], p0[1], 0.003]), np.array([p1[0], p1[1], 0.003]))
    scn.ngeom += 1


def run(viewer=None):
    trail, errs = [], []
    n_ref = n_trail = 0
    if viewer is not None:
        scn = viewer.user_scn
        stride = max(1, L // 400)                # keep the reference to ~400 segments
        pts = ref[::stride, :2]
        with viewer.lock():
            for a, b in zip(pts[:-1], pts[1:]):
                add_capsule(scn, a, b, (0.15, 0.35, 0.95, 0.9), 0.004)
            n_ref = scn.ngeom
            lo, hi = ref[:, :2].min(0), ref[:, :2].max(0)
            viewer.cam.lookat[:] = [*(lo + hi) / 2, 0.0]
            viewer.cam.distance = 1.3 * max(hi - lo) + 0.8
            viewer.cam.elevation = -35
            viewer.cam.azimuth = 140
    for i in range(T):
        t_wall = time.time()
        x, y, th = pose()
        r = ref_at(i)
        v, w = lab8_point_offset((x, y, th), r, k, k, l, shift_ref=shift, w_max=args.w_max)
        data.ctrl[:] = [(v - w * HALF_TRACK) / WHEEL_R, (v + w * HALF_TRACK) / WHEEL_R]
        for _ in range(n_sub):
            mujoco.mj_step(model, data)
        if i < L:
            errs.append(np.hypot(x - r[0], y - r[1]))
        trail.append((x, y))
        if viewer is not None:
            if not viewer.is_running():
                break
            with viewer.lock():
                scn = viewer.user_scn
                scn.ngeom = n_ref + n_trail          # drop last frame's marker
                if len(trail) > 1 and scn.ngeom < scn.maxgeom - 1:
                    add_capsule(scn, trail[-2], trail[-1], (0.9, 0.15, 0.1, 1.0), 0.005)
                    n_trail += 1
                if scn.ngeom < scn.maxgeom:          # green ball at the current reference point
                    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                        np.array([0.02, 0, 0]), np.array([r[0], r[1], 0.02]),
                                        np.eye(3).ravel(), np.array([0.1, 0.8, 0.2, 1.0], np.float32))
                    scn.ngeom += 1
            viewer.sync()
            time.sleep(max(0.0, DT_CTRL / args.speed - (time.time() - t_wall)))
    errs = np.array(errs)
    print(f"{args.trajectory} | {args.controller} k={k} l={l} | robot-center error: "
          f"RMS {np.sqrt(np.mean(errs ** 2)) * 100:.2f} cm, max {errs.max() * 100:.2f} cm")
    return n_ref


if args.no_viewer:
    run()
else:
    import mujoco.viewer
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        run(viewer)
        if not args.no_hold:
            print("Done. Close the window to exit.")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
