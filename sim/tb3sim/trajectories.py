"""Reference trajectories for TurtleBot3 Burger tracking benchmarks.

Every trajectory is sampled at a fixed control period `dt` and returned as an
array of shape [T, 6] with columns:
    x_d, y_d, xdot_d, ydot_d, theta_d, thetadot_d
Trajectories start at the origin with heading 0, so the robot can always start
at the identity pose. After the trajectory ends the reference holds its final
point with zero velocity (padding), and `length` says where the real part ends.

Families
    lab8_bezier    Exactly the Lab 8 code (tb3sim/lab8_ref/trajectory.py, copied
                   from the class repo): 1-3 random cones, push_clear planner,
                   angle-sized Bezier fillets, 0.15 m/s cruise speed profile,
                   sampled with its own sample_trajectory().
    lab8_straight  Same, 'straight' mode (sharp polyline corners).
    figure8        Lemniscate of Gerono with random size.
    random         Random waypoints in a 3 m box, filleted, 0.2 m/s.
    tight          Random waypoints with small fillets (sharp turns), 0.2 m/s.
    limits         Random waypoints driven at the Burger's full limits (0.22 m/s,
                   2.84 rad/s, 100% wheel speed): beyond Lab 8's 2.0 rad/s clip.
Our families respect the wheel speed limit (WHEEL_FRAC of it, for feedback
headroom). The two lab8_* families are left exactly as the class code makes
them, which can briefly exceed it at corners.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np

from .lab8_ref import trajectory as lab8_ref

V_LIMIT = 0.22   # Burger max linear speed, m/s
W_LIMIT = 2.84   # Burger max angular speed, rad/s
LAB8_GOAL = 1.83  # 6 ft in front of the robot, m
HALF_TRACK = 0.08                 # half the wheel separation, m
WHEEL_RIM_MAX = 6.9 * 0.033       # max wheel rim speed, m/s (= burger.xml ctrlrange x radius)
# Each wheel moves at v +- HALF_TRACK * w, so a reference with speed v on a
# path of curvature k needs v * (1 + HALF_TRACK * |k|) <= WHEEL_RIM_MAX.
# Our families keep WHEEL_FRAC of that for feedback headroom; 'limits' uses 1.0.
WHEEL_FRAC = 0.85

FAMILIES = ("lab8_bezier", "lab8_straight", "figure8", "random", "tight", "limits")


# ---------------------------------------------------------------- geometry
def _bezier(p0, p1, p2, p3, n):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def fillet_corners(waypoints: np.ndarray, radius: float, n: int = 30) -> np.ndarray:
    """Round every interior corner with a cubic Bezier (Lab 8 eq. 9-10)."""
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


# ---------------------------------------------------------- Lab 8 planner
def _closest_on_segment(p, q, c):
    d = q - p
    t = np.clip(np.dot(c - p, d) / (np.dot(d, d) + 1e-12), 0.0, 1.0)
    return p + t * d


def push_clear(point, cone, cones, radius, safety=1.3, step=0.05):
    d = point - cone
    n = np.linalg.norm(d)
    d = np.array([0.0, 1.0]) if n < 1e-6 else d / n
    w = cone + d * safety * radius
    for _ in range(100):
        if all(np.linalg.norm(w - c) >= radius for c in cones):
            break
        w = w + d * step
    return w


def avoid_obstacles(start, goal, cones, radius, max_waypoints=10):
    path = [start, goal]
    for _ in range(max_waypoints):
        hit = None
        for i in range(len(path) - 1):
            for c in cones:
                p = _closest_on_segment(path[i], path[i + 1], c)
                if np.linalg.norm(p - c) < radius:
                    hit = (i, p, c)
                    break
            if hit:
                break
        if hit is None:
            break
        i, p, c = hit
        path.insert(i + 1, push_clear(p, c, cones, radius))
    return np.asarray(path)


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


# --------------------------------------------------------------- families
def make_path(family: str, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    if family == "figure8":
        a = rng.uniform(0.5, 1.2)
        s = np.linspace(0, 2 * np.pi, 800)
        path = np.stack([a * np.sin(s), a * np.sin(s) * np.cos(s)], axis=1)
        return path, dict(v_max=0.2, w_max=1.5, a_max=0.5)
    n = rng.integers(5, 9)
    wps = rng.uniform(-1.5, 1.5, size=(n, 2))
    wps = wps[np.concatenate([[True], np.linalg.norm(np.diff(wps, axis=0), axis=1) > 0.3])]
    if family == "random":
        return fillet_corners(wps, rng.uniform(0.15, 0.35)), dict(v_max=0.2, w_max=1.5, a_max=0.5)
    if family == "tight":
        return fillet_corners(wps, rng.uniform(0.03, 0.08)), dict(v_max=0.2, w_max=1.5, a_max=0.5)
    if family == "limits":
        return fillet_corners(wps, rng.uniform(0.05, 0.2)), dict(v_max=V_LIMIT, w_max=W_LIMIT, a_max=1.0,
                                                                  wheel_frac=1.0)
    raise ValueError(f"unknown family {family}")


def make_batch(family: str, n: int, dt: float, t_max: float, seed: int = 0):
    """Returns refs [n, T, 6], lengths [n] (in steps)."""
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
