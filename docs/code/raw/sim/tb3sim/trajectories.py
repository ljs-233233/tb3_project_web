"""Reference trajectories for the TurtleBot3 Burger, plus terminal commands.

    cd ~/tb3_project/sim && source ../.venv-sim/bin/activate
    python -m tb3sim.trajectories list                    # the shared trajectories
    python -m tb3sim.trajectories export                  # (re)write trajectories/*.npz
    python -m tb3sim.trajectories view eight              # watch the Burger follow one in MuJoCo
    python -m tb3sim.trajectories view spiral --speed 3 --controller lab8_shift
    python -m tb3sim.trajectories view eight --controller rl   # trained RL policy (train_rl.py)
    python -m tb3sim.trajectories view star --controller pp    # pure pursuit (also rl_lab8, rl_pp, rl_lab8_op, ...)

Every trajectory is a table sampled every dt = 0.05 s with columns
    x_d, y_d, xdot_d, ydot_d, theta_d, thetadot_d
starting at the origin heading +x, so it begins wherever the robot stands.

How a trajectory is made: shape -> normalize -> timing
  1. shape      a list of (x, y) points (a curve, or waypoints with rounded corners)
  2. normalize  shift to start at (0, 0) and rotate to start heading +x
  3. timing     time_parameterize(): speed up from rest, cruise, slow for bends
                and for the stop, never exceeding the speed, turn-rate and wheel
                speed limits; then sample every dt.

Shared trajectories (the files the ROS node follows on Gazebo and the real robot)
    eight   figure-8 curve
    star    random waypoints with rounded corners, half size (1.4 m x 0.9 m;
            star_full = the original 2.7 m x 1.8 m; star_round = half size with
            10 cm circular-arc corners; both kept as files, not in the shared set)
    sine    sine wave whose amplitude grows from 0 to 30 cm over 2.4 m
    spiral  logarithmic spiral, from 10 cm out to 1 m from its center

Slow copies (extra files): sine_slow, spiral_slow, star_slow, star_round_slow are the
same shapes driven slower, so that following the tracked point (L_POINT ahead of the
center) never needs a wheel faster than SLOW_WHEEL = 0.17 m/s. The real Burger's wheels
top out near 0.19 m/s (odometry, runs/real), but the normal versions need up to 0.25 m/s.

Benchmark families (random batches used by benchmark_lab8.py)
    lab8_bezier / lab8_straight  the class Lab 8 planner (tb3sim/lab8_ref/trajectory.py,
                                 copied from the class repo) with 1-3 random cones
    figure8, random, tight       our shapes at 85% of the wheel speed limit
    limits                       random waypoints at the Burger's full limits
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import time
from pathlib import Path

import numpy as np

from .lab8_ref import trajectory as lab8_ref

DT = 0.05                         # control period, s (= sim.DT_CTRL)
V_LIMIT = 0.22                    # Burger max linear speed, m/s
W_LIMIT = 2.84                    # Burger max angular speed, rad/s
HALF_TRACK = 0.08                 # half the wheel separation, m
WHEEL_RIM_MAX = 6.9 * 0.033       # max wheel rim speed, m/s (= burger.xml ctrlrange x radius)
# Each wheel moves at v +- HALF_TRACK * w, so a reference with speed v on a
# path of curvature k needs v * (1 + HALF_TRACK * |k|) <= WHEEL_RIM_MAX.
# Our shapes keep WHEEL_FRAC of that for feedback headroom; 'limits' uses 1.0.
WHEEL_FRAC = 0.85
DEFAULT_LIMITS = dict(v_max=0.2, w_max=1.5, a_max=0.5)
L_POINT = 0.10                    # tracked point ahead of the center (Lab 8 offset l)
SLOW_WHEEL = 0.17                 # *_slow: fastest wheel needed to track the point, m/s
SLOW = ("sine", "spiral", "star", "star_round")    # trajectories with a *_slow copy

ROOT = Path(__file__).resolve().parents[2]          # ~/tb3_project
TRAJ_DIR = ROOT / "trajectories"
FAMILIES = ("lab8_bezier", "lab8_straight", "figure8", "random", "tight", "limits")


# ---------------------------------------------------------------- geometry
def _bezier(p0, p1, p2, p3, n):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def fillet_corners(waypoints: np.ndarray, radius: float, n: int = 30) -> np.ndarray:
    """Round every interior corner with a cubic Bezier (Lab 8 handout eq. 9-10)."""
    pts = [waypoints[0]]
    for i in range(1, len(waypoints) - 1):
        a, v, c = waypoints[i - 1], waypoints[i], waypoints[i + 1]
        la, lc = np.linalg.norm(a - v), np.linalg.norm(c - v)
        r = min(radius, 0.45 * la, 0.45 * lc)
        if r < 1e-6:
            pts.append(v)
            continue
        p0 = v + r * (a - v) / la
        p3 = v + r * (c - v) / lc
        pts.extend(_bezier(p0, v, v, p3, n))
    pts.append(waypoints[-1])
    return np.asarray(pts)


def resample(path: np.ndarray, ds: float = 0.005) -> np.ndarray:
    """Evenly spaced points every ds meters along the path."""
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-9])
    path = path[keep]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    s_new = np.arange(0.0, s[-1], ds)
    s_new = np.append(s_new, s[-1])
    return np.stack([np.interp(s_new, s, path[:, 0]), np.interp(s_new, s, path[:, 1])], axis=1)


def _heading_curvature(path):
    d = np.gradient(path, axis=0)
    th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    ds = np.linalg.norm(d, axis=1) + 1e-12
    kappa = np.gradient(th) / ds
    return th, kappa


def time_parameterize(path, dt, v_max, w_max, a_max, wheel_frac=WHEEL_FRAC):
    """Trapezoidal speed profile limited by v_max, by w_max (v <= w_max/|k|) and
    by the wheel speed limit (v (1 + HALF_TRACK |k|) <= wheel_frac * WHEEL_RIM_MAX),
    sampled every dt seconds."""
    path = resample(path)
    th, kappa = _heading_curvature(path)
    ds = np.linalg.norm(np.diff(path, axis=0), axis=1)
    k = np.abs(kappa)
    v_lim = np.minimum.reduce([np.full_like(k, v_max), w_max / (k + 1e-9),
                               wheel_frac * WHEEL_RIM_MAX / (1 + HALF_TRACK * k)])
    v = v_lim.copy()
    v[0] = 0.0
    v[-1] = 0.0
    for i in range(len(v) - 1):                      # accelerate forward
        v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2 * a_max * ds[i]))
    for i in range(len(v) - 2, -1, -1):              # brake backward
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a_max * ds[i]))
    v_mid = np.maximum(0.5 * (v[1:] + v[:-1]), 1e-4)
    # Enforce the turn-rate and wheel limits exactly on every short segment
    # (pointwise curvature underestimates sharp turns): a segment that turns by
    # dth needs at least dth / w_max seconds, and its outer wheel travels
    # ds + HALF_TRACK * dth, which must fit within the wheel speed limit.
    dth = np.abs(np.diff(th))
    seg_t = np.maximum.reduce([ds / v_mid, dth / w_max,
                               (ds + HALF_TRACK * dth) / (wheel_frac * WHEEL_RIM_MAX)])
    t = np.concatenate([[0.0], np.cumsum(seg_t)])
    t_s = np.arange(0.0, t[-1], dt)
    x = np.interp(t_s, t, path[:, 0])
    y = np.interp(t_s, t, path[:, 1])
    theta = np.interp(t_s, t, th)
    xd = np.gradient(x, dt)
    yd = np.gradient(y, dt)
    thd = np.gradient(theta, dt)
    return np.stack([x, y, xd, yd, theta, thd], axis=1)


def _normalize(path):
    """Shift/rotate so the path starts at the origin heading along +x."""
    path = path - path[0]
    d = path[min(5, len(path) - 1)] - path[0]
    a = -np.arctan2(d[1], d[0])
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return path @ rot.T


# ------------------------------------------------- Lab 8 code, used as-is
def lab8_trajectory(mode: str, rng: np.random.Generator, dt: float) -> np.ndarray:
    """Plan with the class's trajectory.py and sample it every dt seconds."""
    n_cones = rng.integers(1, 4)
    cones = [(rng.uniform(0.5, 1.4), rng.uniform(-0.25, 0.25)) for _ in range(n_cones)]
    with contextlib.redirect_stdout(io.StringIO()):          # silence planner warnings
        timed = lab8_ref.plan_trajectory(cones, (0.0, 0.0, 0.0), mode=mode, plot=False)
    ts = np.arange(0.0, timed[-1][0], dt)
    s = np.array([lab8_ref.sample_trajectory(timed, t)[:4] for t in ts])
    theta = np.empty(len(ts))
    prev = timed[0][3]
    for i, (vx, vy) in enumerate(s[:, 2:4]):
        if np.hypot(vx, vy) > 1e-4:
            prev = np.arctan2(vy, vx)
        theta[i] = prev
    theta = np.unwrap(theta)
    return np.column_stack([s, theta, np.gradient(theta, dt)])


# ------------------------------------------------------ benchmark families
def make_path(family: str, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    if family == "figure8":
        a = rng.uniform(0.5, 1.2)
        s = np.linspace(0, 2 * np.pi, 800)
        path = np.stack([a * np.sin(s), a * np.sin(s) * np.cos(s)], axis=1)
        return path, dict(DEFAULT_LIMITS)
    n = rng.integers(5, 9)
    wps = rng.uniform(-1.5, 1.5, size=(n, 2))
    wps = wps[np.concatenate([[True], np.linalg.norm(np.diff(wps, axis=0), axis=1) > 0.3])]
    if family == "random":
        return fillet_corners(wps, rng.uniform(0.15, 0.35)), dict(DEFAULT_LIMITS)
    if family == "tight":
        return fillet_corners(wps, rng.uniform(0.03, 0.08)), dict(DEFAULT_LIMITS)
    if family == "limits":
        return fillet_corners(wps, rng.uniform(0.05, 0.2)), dict(v_max=V_LIMIT, w_max=W_LIMIT, a_max=1.0,
                                                                  wheel_frac=1.0)
    raise ValueError(f"unknown family {family}")


def make_batch(family: str, n: int, dt: float, t_max: float, seed: int = 0):
    """n random trajectories of one family. Returns refs [n, T, 6], lengths [n] (in steps)."""
    rng = np.random.default_rng(seed)
    T = int(round(t_max / dt))
    refs = np.zeros((n, T, 6), np.float32)
    lengths = np.zeros(n, np.int32)
    i = 0
    while i < n:
        if family.startswith("lab8_"):
            traj = lab8_trajectory(family.split("_")[1], rng, dt)
        else:
            path, kw = make_path(family, rng)
            traj = time_parameterize(_normalize(resample(path, 0.002)), dt, **kw)
        L = len(traj)
        if L > T:          # too long for the horizon: draw another
            continue
        refs[i, :L] = traj
        refs[i, L:, :2] = traj[-1, :2]
        refs[i, L:, 4] = traj[-1, 4]
        lengths[i] = L
        i += 1
    return refs, lengths


# ------------------------------------------------ shared named trajectories
def _sine_path():
    """Sine wave along x whose amplitude grows linearly from 0 to 30 cm:
    3 periods of 0.8 m over 2.4 m, so each bend is sharper than the last."""
    x = np.linspace(0.0, 2.4, 3000)
    amp = 0.30 * x / 2.4
    return np.stack([x, amp * np.sin(2 * np.pi * x / 0.8)], axis=1)


def _spiral_path():
    """Logarithmic spiral r = r0 * exp(b * phi), from r0 = 10 cm out to 1 m
    (b = 0.15, about 2.4 turns): starts with tight turns that open up."""
    b, r0, r1 = 0.15, 0.10, 1.0
    phi = np.linspace(0.0, np.log(r1 / r0) / b, 4000)
    r = r0 * np.exp(b * phi)
    return np.stack([r * np.cos(phi), r * np.sin(phi)], axis=1)


STAR_SCALE = 0.5          # the original star (2.7 m x 1.8 m) was too big for the lab floor


STAR_ROUND_RADIUS = 0.10  # star_round: corner arc radius (m)


def _star_waypoints():
    """Full-size star: the 5th accepted draw of family 'random', seed 303 (the same draw
    make_batch('random', 5, DT, 120.0, seed=303) keeps). Returns (waypoints, fillet radius)."""
    rng = np.random.default_rng(303)
    kept = 0
    while True:                                  # same random draws as make_path('random')
        n = rng.integers(5, 9)
        wps = rng.uniform(-1.5, 1.5, size=(n, 2))
        wps = wps[np.concatenate([[True], np.linalg.norm(np.diff(wps, axis=0), axis=1) > 0.3])]
        radius = rng.uniform(0.15, 0.35)
        path = _normalize(resample(fillet_corners(wps, radius), 0.002))
        if len(time_parameterize(path, DT, **DEFAULT_LIMITS)) > int(round(120.0 / DT)):
            continue                             # make_batch's 'too long' rejection
        kept += 1
        if kept == 5:
            return wps, radius


def _star_path():
    """The full-size star path (Bezier-rounded corners), normalized."""
    wps, radius = _star_waypoints()
    return _normalize(resample(fillet_corners(wps, radius), 0.002))


def _arc_fit(a, v, c, radius, max_frac):
    """Corner a -> v -> c: unit directions in/out, heading change, and the arc's tangent
    distance d and radius rho (radius shrunk so d <= max_frac of each segment)."""
    u1, u2 = (v - a) / np.linalg.norm(v - a), (c - v) / np.linalg.norm(c - v)
    turn = np.arccos(np.clip(u1 @ u2, -1.0, 1.0))
    t = np.tan(turn / 2)
    d = min(radius * t, max_frac * np.linalg.norm(v - a), max_frac * np.linalg.norm(c - v))
    return u1, u2, turn, d, d / max(t, 1e-12)


def arc_corners(waypoints: np.ndarray, radius: float, n: int = 60, max_frac: float = 0.45) -> np.ndarray:
    """Replace every interior corner by a circular arc of `radius` tangent to both
    segments (constant turn radius through the corner). Where a corner is too sharp
    for that radius (the arc would need more than max_frac of a segment), the radius
    shrinks to fit."""
    pts = [waypoints[0]]
    for i in range(1, len(waypoints) - 1):
        a, v, c = waypoints[i - 1], waypoints[i], waypoints[i + 1]
        u1, u2, turn, d, rho = _arc_fit(a, v, c, radius, max_frac)
        if turn < 1e-6:
            pts.append(v)
            continue
        p0 = v - d * u1                                          # arc start, on the incoming segment
        side = np.sign(u1[0] * u2[1] - u1[1] * u2[0])            # +1 left turn, -1 right turn
        center = p0 + side * rho * np.array([-u1[1], u1[0]])
        a0 = np.arctan2(*(p0 - center)[::-1])
        ang = a0 + side * np.linspace(0.0, turn, n)
        pts.extend(center + rho * np.stack([np.cos(ang), np.sin(ang)], 1))
    pts.append(waypoints[-1])
    return np.asarray(pts)


def _star_round_path():
    """Half-size star with circular-arc corners (STAR_ROUND_RADIUS where it fits).
    An arc inside a sharp tip would cut the point off (a 10 cm arc in a 24 deg tip
    starts 47 cm before it), so each corner is first pushed outward along its
    bisector until the arc's apex lands on the original tip: same points, round turns.
    The star's last segment doubles straight back (a 180 deg corner no arc fits),
    so it is dropped: the path ends at the last tip."""
    wps, _ = _star_waypoints()
    w = STAR_SCALE * wps[:-1]
    for _ in range(5):                                       # pushing changes the angles a little: repeat
        moved = w.copy()
        for i in range(1, len(w) - 1):
            u1, u2, turn, d, rho = _arc_fit(w[i - 1], w[i], w[i + 1], STAR_ROUND_RADIUS, 0.5)
            half_wedge = (np.pi - turn) / 2
            out = (u1 - u2) / np.linalg.norm(u1 - u2)        # from inside the corner out through the tip
            apex = w[i] - out * rho * (1 / np.sin(half_wedge) - 1)               # arc apex now
            target = STAR_SCALE * wps[i]
            moved[i] = w[i] + (target - apex)                # shift so the apex hits the original tip
        w = moved
    return _normalize(resample(arc_corners(w, STAR_ROUND_RADIUS, max_frac=0.5), 0.002))


SHARED = {
    "eight": "figure-8 curve (family figure8, seed 302, 5th draw)",
    "star": "random waypoints with rounded corners (family random, seed 303, 5th draw), "
            f"scaled to {STAR_SCALE:g}x (star_full = original size, not in the shared set)",
    "sine": "sine wave, amplitude growing 0 -> 30 cm over 2.4 m",
    "spiral": "logarithmic spiral, 10 cm -> 1 m from its center",
}
EXTRA = {   # extra trajectory files, not in the shared test set
    "star_full": "the original star, 2.7 m x 1.8 m",
    "star_round": f"half-size star with circular-arc corners (radius up to {100 * STAR_ROUND_RADIUS:.0f} cm)",
    **{f"{n}_slow": f"{n}, driven slower so no wheel needs more than {SLOW_WHEEL} m/s" for n in SLOW},
}


def point_wheel_speed(r, l=L_POINT, dt=DT):
    """Wheel speeds [L, 2] (left, right) a robot needs to keep the point l ahead of its
    center exactly on reference r. The command is unique (Lab 8 handout eq. 21 with
    zero error): v = cos(th) xd' + sin(th) yd', th' = (-sin(th) xd' + cos(th) yd') / l,
    starting along the path; wheels = v -+ HALF_TRACK th'. Same as
    pure_pursuit.center_reference() in the ROS package."""
    vx, vy = r[:, 2].astype(float), r[:, 3].astype(float)
    f = lambda th, ax, ay: (-np.sin(th) * ax + np.cos(th) * ay) / l
    th = np.empty(len(r))
    th[0] = cur = float(r[0, 4])
    n, h = 10, dt / 10
    for i in range(len(r) - 1):                       # midpoint rule, velocity interpolated
        for j in range(n):
            a0, am = j / n, (j + 0.5) / n
            ax0, ay0 = (1 - a0) * vx[i] + a0 * vx[i + 1], (1 - a0) * vy[i] + a0 * vy[i + 1]
            axm, aym = (1 - am) * vx[i] + am * vx[i + 1], (1 - am) * vy[i] + am * vy[i + 1]
            cur = cur + h * f(cur + 0.5 * h * f(cur, ax0, ay0), axm, aym)
        th[i + 1] = cur
    v = np.cos(th) * vx + np.sin(th) * vy
    w = f(th, vx, vy)
    return np.stack([v - HALF_TRACK * w, v + HALF_TRACK * w], axis=1)


def _timed(name, dt, scale=1.0):
    """Reference table for a named shape, every speed limit times `scale`
    (scale < 1 = the same speed profile, slowed down: v x scale, time / scale)."""
    lim = dict(v_max=DEFAULT_LIMITS["v_max"] * scale, w_max=DEFAULT_LIMITS["w_max"] * scale,
               a_max=DEFAULT_LIMITS["a_max"] * scale ** 2, wheel_frac=WHEEL_FRAC * scale)
    if name in ("star", "star_full"):
        path = _star_path()
        if name == "star":                       # half size: fits a ~1.5 m x 1 m lab floor
            path = path * STAR_SCALE
    elif name == "star_round":
        path = _star_round_path()
    else:
        shapes = {"sine": _sine_path, "spiral": _spiral_path}
        if name not in shapes:
            raise ValueError(f"unknown trajectory '{name}', choose from {', '.join([*SHARED, *EXTRA])}")
        path = _normalize(resample(shapes[name](), 0.002))
    return time_parameterize(path, dt, **lim).astype(np.float32)


def shared_trajectory(name: str, dt: float = DT) -> np.ndarray:
    """The reference table [L, 6] for one shared trajectory."""
    if name == "eight":
        refs, lens = make_batch("figure8", 5, dt, 120.0, seed=302)
        return refs[4, :lens[4]]
    if name.endswith("_slow") and name[:-5] in SLOW:
        # Slowing every limit by s scales all speeds by exactly s (same shape, same
        # profile), and with them the wheel speeds the tracked point needs.
        base = name[:-5]
        need = np.abs(point_wheel_speed(_timed(base, dt))).max()
        scale = min(1.0, SLOW_WHEEL / need)
        for _ in range(5):                       # sampling makes the scaling not quite exact
            r = _timed(base, dt, scale)
            need = np.abs(point_wheel_speed(r)).max()
            if need <= SLOW_WHEEL:
                return r
            scale *= SLOW_WHEEL / need * 0.999
        raise RuntimeError(f"{name}: could not get the wheel need under {SLOW_WHEEL} m/s")
    return _timed(name, dt)


def _describe(r):
    size = r[:, :2].max(0) - r[:, :2].min(0)
    need = np.abs(point_wheel_speed(r)).max()
    return f"{len(r) * DT:5.1f} s, {size[0]:.1f} m x {size[1]:.1f} m, fastest wheel needed {need:.3f} m/s"


def export(names=None):
    """Write trajectories/<name>.npz for each shared trajectory (ref, dt, family)."""
    TRAJ_DIR.mkdir(exist_ok=True)
    for name in names or [*SHARED, *EXTRA]:
        r = shared_trajectory(name)
        np.savez_compressed(TRAJ_DIR / f"{name}.npz", ref=r, dt=DT, family=name)
        print(f"{name:16s} {_describe(r)}  -> {TRAJ_DIR / name}.npz")


def load(name: str) -> np.ndarray:
    """Read trajectories/<name>.npz (what the ROS node uses)."""
    return np.load(TRAJ_DIR / f"{name}.npz")["ref"].astype(float)


# ------------------------------------------------------------------ viewer
def view(name, controller="lab8", k=None, l=None, w_max=2.0, speed=1.0, gpu=False, window=True):
    """Drive the Burger along trajectories/<name>.npz in the MuJoCo viewer.
    Blue = reference, red = robot center, green ball = current reference point."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    wsl = Path("/proc/version").exists() and "microsoft" in Path("/proc/version").read_text().lower()
    if wsl and not gpu:   # WSL's GPU driver leaves ghost shadows; Mesa software rendering does not
        os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    import mujoco
    from .sim import DT_CTRL, XML, WHEEL_R
    sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "tb3_tracking"))
    from tb3_tracking.controllers import lab8_point_offset
    from tb3_tracking import pure_pursuit, rl_policy
    assert DT_CTRL == DT

    file = rl_policy.policy_file(controller)       # rl* controllers: policies/<file>; else None
    policy = rl_policy.Policy(ROOT / "policies" / file) if file else None
    if policy is not None:                       # gains and offset are fixed by the policy
        base = None if policy.base == "none" else policy.base
        k, l = rl_policy.LAB8_K, rl_policy.L_POINT
    else:
        base = "pp" if controller == "pp" else "lab8"
        k = k if k is not None else {"lab8": 1.0, "lab8_shift": 2.0}.get(controller)
        l = l if l is not None else {"lab8_shift": 0.05}.get(controller, 0.10)
    shift = controller == "lab8_shift"
    ref = load(name)
    L, T = len(ref), len(ref) + int(3.0 / DT)
    center = pure_pursuit.center_reference(ref, l, DT) if base == "pp" else None
    n_tau = int(round(pure_pursuit.TAU / DT))

    def ref_row(i, table=ref):                   # past the end: hold the last point, zero velocity
        r = table[min(i, L - 1)].copy()
        if i >= L:
            r[[2, 3, 5]] = 0.0
        return r
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    data.qpos[0] = 0.0 if shift else -l          # lab8: the offset point starts on the path
    mujoco.mj_forward(model, data)
    n_sub = int(round(DT / model.opt.timestep))

    def capsule(scn, a, b, rgba, width):
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.array(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                             np.array([a[0], a[1], 0.003]), np.array([b[0], b[1], 0.003]))
        scn.ngeom += 1

    def run(viewer=None):
        trail, errs, n_ref, n_trail = [], [], 0, 0
        if viewer is not None:
            with viewer.lock():
                pts = ref[:: max(1, L // 120), :2]   # ~120 segments: each one costs render time
                for a, b in zip(pts[:-1], pts[1:]):
                    capsule(viewer.user_scn, a, b, (0.2, 0.55, 1.0, 0.9), 0.005)
                n_ref = viewer.user_scn.ngeom
                lo, hi = ref[:, :2].min(0), ref[:, :2].max(0)
                viewer.cam.lookat[:] = [*(lo + hi) / 2, 0.0]
                viewer.cam.distance = 1.1 * max(hi - lo) + 0.6
                viewer.cam.elevation, viewer.cam.azimuth = -35, 140
        for i in range(T):
            t_wall = time.time()
            q = data.qpos[3:7]
            x, y = data.qpos[0], data.qpos[1]
            th = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            r = ref_row(i)
            if base == "lab8":
                bc = lab8_point_offset((x, y, th), r, k, k, l, shift_ref=shift, w_max=w_max)
            elif base == "pp":
                bc = pure_pursuit.pure_pursuit((x, y, th), ref_row(i, center), ref_row(i + n_tau, center),
                                               pure_pursuit.KV, w_max=w_max)
            else:
                bc = None
            if policy is not None:
                v, w = policy((x, y, th), [ref_row(i + j) for j in rl_policy.LOOKAHEAD], bc)
            else:
                v, w = bc
            data.ctrl[:] = [(v - w * HALF_TRACK) / WHEEL_R, (v + w * HALF_TRACK) / WHEEL_R]
            for _ in range(n_sub):
                mujoco.mj_step(model, data)
            px, py = (x + l * np.cos(th), y + l * np.sin(th)) if not shift else (x, y)
            if i < L:
                errs.append(np.hypot(px - r[0], py - r[1]))
            trail.append((x, y))
            if viewer is not None:
                if not viewer.is_running():
                    break
                with viewer.lock():
                    scn = viewer.user_scn
                    scn.ngeom = n_ref + n_trail
                    if i % 4 == 0 and len(trail) > 4 and scn.ngeom < scn.maxgeom - 1:
                        capsule(scn, trail[-5], trail[-1], (1.0, 0.2, 0.1, 1.0), 0.006)
                        n_trail += 1
                    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                        np.array([0.025, 0, 0]), np.array([r[0], r[1], 0.025]),
                                        np.eye(3).ravel(), np.array([0.15, 0.9, 0.25, 1.0], np.float32))
                    scn.ngeom += 1
                viewer.sync()
                time.sleep(max(0.0, DT / speed - (time.time() - t_wall)))
        errs = np.array(errs)
        point = "robot center" if shift else f"point {l} m ahead"
        gains = ("" if policy is not None else
                 f" tau={pure_pursuit.TAU} kv={pure_pursuit.KV}" if base == "pp" else f" k={k} l={l}")
        print(f"{name} | {controller}{gains} | error of the {point}: "
              f"RMS {np.sqrt(np.mean(errs ** 2)) * 100:.2f} cm, max {errs.max() * 100:.2f} cm")

    if not window:
        run()
        return
    import mujoco.viewer
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        run(viewer)
        print("Done. Close the window to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


# ---------------------------------------------------------- terminal commands
def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m tb3sim.trajectories", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="show the shared trajectories")
    e = sub.add_parser("export", help="write trajectories/<name>.npz")
    e.add_argument("names", nargs="*", help=f"default: all ({', '.join([*SHARED, *EXTRA])})")
    v = sub.add_parser("view", help="watch the Burger follow a trajectory in MuJoCo")
    v.add_argument("name", choices=[*SHARED, *EXTRA])
    sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "tb3_tracking"))
    from tb3_tracking.rl_policy import rl_controllers
    v.add_argument("--controller", choices=["lab8", "lab8_shift", "pp", *rl_controllers(ROOT / "policies")],
                   default="lab8", help="pp = pure pursuit; rl / rl_lab8 / rl_pp = trained policies in "
                   "policies/rl_{pure,lab8,pp}.npz; rl_lab8_op etc. = other versions (policies/rl_lab8_op.npz)")
    v.add_argument("--k", type=float, help="gain k1 = k2 (default 1.0 for lab8)")
    v.add_argument("--l", type=float, help="offset l in m (default 0.10 for lab8)")
    v.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    v.add_argument("--gpu", action="store_true", help="use the GPU driver (may show ghost shadows in WSL)")
    v.add_argument("--no-window", action="store_true", help="just simulate and print the error")
    a = p.parse_args(argv)
    if a.cmd == "list":
        for name, desc in {**SHARED, **EXTRA}.items():
            f = TRAJ_DIR / f"{name}.npz"
            info = _describe(load(name)) if f.exists() else "not exported yet"
            print(f"{name:16s} {desc}\n                 {info}")
    elif a.cmd == "export":
        export(a.names)
    else:
        view(a.name, a.controller, a.k, a.l, speed=a.speed, gpu=a.gpu, window=not a.no_window)


if __name__ == "__main__":
    main()
