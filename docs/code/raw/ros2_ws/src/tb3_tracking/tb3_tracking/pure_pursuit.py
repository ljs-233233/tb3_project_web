"""Pure pursuit, shared by the simulation (xp = jax.numpy) and the ROS node (xp = numpy).

The task is the same as for Lab 8 and the RL policies: keep the point L = 0.10 m
in front of the robot center on the reference (the trajectory files describe the
path of that point), scored at every instant. Pure pursuit is a path follower
for the robot center, so it runs in two steps:

1. center_reference(): the center trajectory that puts the point exactly on the
   reference. It is the zero dynamics of the offset point (Lab 8 handout eq. 21
   with zero error):
       v = cos(th) xd' + sin(th) yd',   th' = (-sin(th) xd' + cos(th) yd') / l,
       center = (x_d, y_d) - l (cos th, sin th)
   computed once per trajectory (offline in the simulation, at start-up in the node).

2. pure_pursuit(): classic pure pursuit on that center path.
       carrot  the center reference TAU seconds ahead, so the lookahead distance
               grows with speed (L_d ~ v TAU, as in adaptive pure pursuit)
       steer   curvature of the arc through the carrot, kappa = 2 y_b / L_d^2
               (y_b = the carrot's sideways offset in the robot frame)
       speed   reference speed + KV x (how far behind the reference's current
               point the robot is), so it keeps to the reference's timing
       w = v kappa; if that exceeds w_max, |v| is lowered so the arc is kept
               (regulated pure pursuit).
   v may be negative: around sharp corners the center has to back up for the
   point to stay on the path (11% of the 'star' trajectory). The arc through a
   carrot behind the robot has the same curvature formula, so w = v kappa
   holds in both directions (bidirectional pure pursuit).
   No heading or turn-rate feedforward: the steering comes from geometry alone.

3. pure_pursuit_imu(): uneven terrain. The same pure pursuit with tunable
   (tau, kv), plus IMU slope feedforward from the gravity direction in the robot
   frame grav = (g_fwd, g_left, g_up) (flat: (0, 0, -1)):
       v += c_v * g_fwd     uphill (nose up) has g_fwd < 0
       w += c_w * g_left    a side slope twists the robot
   c_v = c_w = 0 is "no IMU" (pp_terrain). Gains tuned by sim/tune_gains.py.
   guard = 1 (pp_imu_terrain): the command also goes through tip_guard.limit (gentle
   braking downhill so the Burger does not pitch onto its nose).
   params = (tau, kv, c_v, c_w, guard); the carrot is the center reference tau s
   ahead; state = (previous v,).
   The robot never sees the terrain itself: only this IMU reading.
"""
import numpy as np

from tb3_tracking import tip_guard

V_MAX = 0.22
W_MAX = 2.0
LD_MIN = 0.05        # m: floor on the lookahead distance (the carrot is close when the reference is slow)
TAU = 0.4            # s: default lookahead time; a multiple of the 0.05 s control period
KV = 4.0             # 1/s: default speed gain on the along-track error
# (TAU, KV) = (0.4, 4) is near the best average error over the four shared
# trajectories on the ideal unicycle and with 100 ms of command delay.
L = 0.10             # m: the tracked point (center references are built for it)
N_PARAMS = 5
DEFAULT = (TAU, KV, 0.0, 0.0, 0.0)                # pure_pursuit_imu params = plain pure pursuit
DEFAULT_IMU = (TAU, KV, 0.0, 0.0, 1.0)            # + tip guard
NAMES = ("tau", "kv", "c_v", "c_w", "guard")


def init_state(xp=np):
    return xp.zeros(1)


def full_params(params, imu):
    """Gains saved before the tip guard existed (4 numbers) -> 5 (guard on for the IMU variant)."""
    params = list(params)
    return params + [1.0 if imu else 0.0] * (N_PARAMS - len(params))


def center_reference(ref, l, dt, length=None, substeps=10):
    """Point reference [..., T, 6] (x_d, y_d, xdot_d, ydot_d, theta_d, thetadot_d) ->
    center reference [..., T, 6] (x_c, y_c, xdot_c, ydot_c, theta, thetadot).

    length [...]: number of real rows; later rows are padding, where the center is held.
    theta starts at theta_d of the first row (the robot starts facing along the path)."""
    ref = np.asarray(ref, float)
    T = ref.shape[-2]
    lead = ref.shape[:-2]
    length = np.full(lead, T) if length is None else np.asarray(length)
    vx, vy = ref[..., 2], ref[..., 3]

    def f(th, ax, ay):
        return (-np.sin(th) * ax + np.cos(th) * ay) / l

    th = np.empty(lead + (T,))
    cur = ref[..., 0, 4].copy()
    th[..., 0] = cur
    h = dt / substeps
    for i in range(T - 1):                       # midpoint rule, velocity interpolated within the step
        new = cur
        for j in range(substeps):
            a0, am = j / substeps, (j + 0.5) / substeps
            ax0, ay0 = (1 - a0) * vx[..., i] + a0 * vx[..., i + 1], (1 - a0) * vy[..., i] + a0 * vy[..., i + 1]
            axm, aym = (1 - am) * vx[..., i] + am * vx[..., i + 1], (1 - am) * vy[..., i] + am * vy[..., i + 1]
            new = new + h * f(new + 0.5 * h * f(new, ax0, ay0), axm, aym)
        cur = np.where(i + 1 < length, new, cur)
        th[..., i + 1] = cur
    c, s = np.cos(th), np.sin(th)
    v = c * vx + s * vy
    out = np.empty_like(ref)
    out[..., 0] = ref[..., 0] - l * c
    out[..., 1] = ref[..., 1] - l * s
    out[..., 2] = v * c
    out[..., 3] = v * s
    out[..., 4] = th
    out[..., 5] = f(th, vx, vy)
    return out


def pure_pursuit(pose, c_now, c_ahead, kv=KV, v_max=V_MAX, w_max=W_MAX, xp=np, ld_min=LD_MIN):
    """pose (x, y, theta) of the robot center; c_now / c_ahead: center-reference rows
    now and TAU seconds ahead (the carrot). ld_min: floor on the lookahead distance
    (default LD_MIN; sim/tune_classical.py tunes it). Returns (v, w)."""
    x, y, th = pose[0], pose[1], pose[2]
    c, s = xp.cos(th), xp.sin(th)
    dx, dy = c_ahead[0] - x, c_ahead[1] - y
    xb, yb = c * dx + s * dy, -s * dx + c * dy              # carrot in the robot frame
    kappa = 2.0 * yb / xp.maximum(xb * xb + yb * yb, ld_min ** 2)
    ahead = c * (c_now[0] - x) + s * (c_now[1] - y)          # > 0: robot is behind the reference
    v_ref = xp.cos(c_now[4]) * c_now[2] + xp.sin(c_now[4]) * c_now[3]
    v = xp.clip(v_ref + kv * ahead, -v_max, v_max)
    v = xp.clip(v, -w_max / xp.maximum(xp.abs(kappa), 1e-6), w_max / xp.maximum(xp.abs(kappa), 1e-6))
    w = xp.clip(v * kappa, -w_max, w_max)
    return v, w


def pure_pursuit_imu(pose, c_now, c_ahead, grav, params, state, xp=np, v_max=V_MAX, w_max=W_MAX):
    """Pure pursuit + IMU slope feedforward (+ tip guard). params (tau, kv, c_v, c_w, guard);
    c_ahead must be the center reference params[0] s ahead (the caller samples it);
    state = (previous v,). Returns (v, w, new state)."""
    kv, c_v, c_w, guard = params[1], params[2], params[3], params[4]
    v, w = pure_pursuit(pose, c_now, c_ahead, kv, v_max=v_max, w_max=w_max, xp=xp)
    v, w = xp.clip(v + c_v * grav[0], -v_max, v_max), xp.clip(w + c_w * grav[1], -w_max, w_max)
    vg, wg = tip_guard.limit(v, w, state[0], grav, xp=xp)
    v, w = xp.where(guard > 0.5, vg, v), xp.where(guard > 0.5, wg, w)
    return v, w, xp.stack([v])
