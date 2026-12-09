"""Lab 8 point-offset controller with integral action and IMU slope feedforward.

Same code in the simulation (xp = jax.numpy, batched on the GPU) and in the ROS
node (xp = numpy), like rl_policy.py.

Lab 8 (class code, shift_ref=False): the point l ahead of the robot follows the
reference. On top of it:
    integral   ki * integral of the point's error (world frame), clamped to
               +-i_max (anti-windup). Removes the steady error a slope causes.
    IMU        feedforward from the gravity direction in the robot frame
               grav = (g_fwd, g_left, g_up) (flat: (0, 0, -1)):
                   v += c_v * g_fwd     uphill (nose up) has g_fwd < 0
                   w += c_w * g_left    a side slope twists the robot
               c_v = c_w = 0 is "no IMU". The gains are tuned automatically
               (sim/tune_gains.py), signs included.
    tip guard  guard = 1: the command goes through tip_guard.limit (IMU tilt ->
               gentle braking downhill, so the Burger does not pitch onto its nose).
The robot never sees the terrain itself: only this IMU reading.

params = (k1, k2, ki, i_max, c_v, c_w, guard); state = (integral x, integral y,
previous v), zero at the start of a run. lab8_int_terrain = guard 0, lab8_imu_terrain = guard 1.
"""
import numpy as np

from tb3_tracking import tip_guard

L = 0.10
V_LIMIT = 0.22
W_MAX = 2.0
DT = 0.05
N_PARAMS = 7
DEFAULT = (1.0, 1.0, 0.0, 0.05, 0.0, 0.0, 0.0)          # = class Lab 8
DEFAULT_IMU = (1.0, 1.0, 0.0, 0.05, 0.0, 0.0, 1.0)      # + tip guard
NAMES = ("k1", "k2", "ki", "i_max", "c_v", "c_w", "guard")


def init_state(xp=np):
    return xp.zeros(3)


def full_params(params, imu):
    """Gains saved before the tip guard existed (6 numbers) -> 7 (guard on for the IMU variant)."""
    params = list(params)
    return params + [1.0 if imu else 0.0] * (N_PARAMS - len(params))


def control(pose, ref, grav, params, state, xp=np, w_max=W_MAX):
    """pose (x, y, theta); ref (x_d, y_d, xdot_d, ydot_d, theta_d, thetadot_d) now;
    grav (3,) IMU gravity direction in the robot frame. Returns v, w, new state."""
    k1, k2, ki, i_max, c_v, c_w, guard = (params[i] for i in range(7))
    x, y, th = pose[0], pose[1], pose[2]
    c, s = xp.cos(th), xp.sin(th)
    ea = ref[0] - (x + L * c)
    eb = ref[1] - (y + L * s)
    integ = xp.clip(state[:2] + DT * xp.stack([ea, eb]), -i_max, i_max)
    ua = ref[2] + k1 * ea + ki * integ[0]
    ub = ref[3] + k2 * eb + ki * integ[1]
    v = c * ua + s * ub + c_v * grav[0]
    w = (-s * ua + c * ub) / L + c_w * grav[1]
    v, w = xp.clip(v, -V_LIMIT, V_LIMIT), xp.clip(w, -w_max, w_max)
    vg, wg = tip_guard.limit(v, w, state[2], grav, xp=xp)
    v, w = xp.where(guard > 0.5, vg, v), xp.where(guard > 0.5, wg, w)
    return v, w, xp.concatenate([integ, xp.stack([v])])


def gravity_body(q, xp=np):
    """Unit gravity direction in the robot frame (x forward, y left, z up) from an
    orientation quaternion (w, x, y, z), e.g. the /imu message's orientation
    (note sensor_msgs/Imu stores x, y, z, w). Flat: (0, 0, -1)."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return -xp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])
