"""Trajectory-tracking controllers. All are pure JAX functions:

    controller(state, ref, params) -> (v, w)

state  = (x, y, theta) of the robot center (base_link)
ref    = (x_d, y_d, xdot_d, ydot_d, theta_d, thetadot_d) at the current time
params = controller-specific array

pure_pursuit is the exception: it needs the center reference (see
ros2_ws/.../pure_pursuit.py) now and TAU seconds ahead, so it takes a window
of rows (sim.make_window_rollout).

Outputs are clipped to the Burger's limits, as the real robot's firmware does.
"""
import sys
from pathlib import Path

import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros2_ws" / "src" / "tb3_tracking"))
from tb3_tracking import lab8_imu, rl_policy  # noqa: E402  (shared with the ROS node)
from tb3_tracking import pure_pursuit as PPC  # noqa: E402

DT = 0.05                 # control period (= sim.DT_CTRL)

V_LIMIT = 0.22
W_LIMIT = 2.84


def clip_cmd(v, w, w_max=W_LIMIT):
    return jnp.clip(v, -V_LIMIT, V_LIMIT), jnp.clip(w, -w_max, w_max)


def lab8_point_offset(state, ref, params, shift_ref=True, w_max=2.0):
    """Lab 8 point-offset control (handout eq. 15-21).

    params = (k1, k2, l): proportional gains on the a/b errors, offset distance.

    The point (a, b) = (x + l cos th, y + l sin th) obeys
        [a_dot, b_dot] = A(th) [v, w],  A = [[cos th, -l sin th], [sin th, l cos th]]
    so [v, w] = A^-1 ([xd_dot, yd_dot] + K [xd - a, yd - b])        (eq. 21).

    shift_ref=False is the class Lab 8 code (turtlebot_control.py): the path is
    planned from the offset point, so the offset point (not the center) is
    what follows it.
    shift_ref=True makes the offset point track the reference's own offset
    point (x_d + l cos th_d, ...), so the robot center follows the path.
    w_max=2.0 matches MAX_ANGULAR in the Lab 8 code (the robot allows 2.84).
    """
    x, y, th = state
    xd, yd, vxd, vyd, thd, wd = ref
    k1, k2, l = params
    if shift_ref:
        ad = xd + l * jnp.cos(thd)
        bd = yd + l * jnp.sin(thd)
        vad = vxd - l * jnp.sin(thd) * wd
        vbd = vyd + l * jnp.cos(thd) * wd
    else:
        ad, bd, vad, vbd = xd, yd, vxd, vyd
    a = x + l * jnp.cos(th)
    b = y + l * jnp.sin(th)
    ua = vad + k1 * (ad - a)
    ub = vbd + k2 * (bd - b)
    v = jnp.cos(th) * ua + jnp.sin(th) * ub
    w = (-jnp.sin(th) * ua + jnp.cos(th) * ub) / l
    return clip_cmd(v, w, w_max)


def pure_pursuit(state, rows, params, w_max=2.0):
    """Pure pursuit on the center reference (shared code in tb3_tracking/pure_pursuit.py).

    rows   = center-reference rows at t, t + DT, ..., t + n DT (sim.make_window_rollout)
    params = (tau, kv): lookahead time in s (rounded to whole control steps), speed gain.
    """
    tau, kv = params
    k = jnp.round(tau / DT).astype(jnp.int32)
    return PPC.pure_pursuit(state, rows[0], rows[k], kv, w_max=w_max, xp=jnp)


# ------------------------------------------------- sensor controllers (terrain)
# Signature for sim.make_sensor_rollout:
#     controller(pose, rows, grav, vel, params, cstate) -> (v, w, cstate)
# rows [n, 12] = reference rows now, 1 step ahead, ...: columns 0-5 the point
# reference, 6-11 the matching center reference (pure pursuit), see sensor_refs().
# The control laws themselves live in ros2_ws/.../tb3_tracking (one source for
# simulation and robot); these wrappers only adapt the arguments.
import numpy as np                                       # noqa: E402

PP_STEPS = int(round(rl_policy.PP_TAU / DT))             # residual-on-pp carrot (fixed by the policy)
RL_ROWS = max(rl_policy.LOOKAHEAD) + 1
PP_ROWS = RL_ROWS                                        # tuned tau up to (PP_ROWS - 1) * DT = 1 s


def sensor_refs(refs, lens=None):
    """Point references [..., T, 6] -> [..., T, 12] with the center reference appended
    (rigid motions commute with center_reference, so placed paths work as-is)."""
    refs = np.asarray(refs, np.float32)
    cen = PPC.center_reference(refs, rl_policy.L_POINT, DT, lens)
    return np.concatenate([refs, cen.astype(np.float32)], -1)


def base_command(base, pose, ref_now, cen_now, cen_ahead):
    """Residual policies' base controller (v, w) (None for pure RL). ref_now: point-reference
    row now; cen_now / cen_ahead: center-reference rows now and PP_STEPS ahead."""
    if base == "none":
        return None
    if base == "lab8":
        v, w = lab8_point_offset(pose, ref_now, (rl_policy.LAB8_K, rl_policy.LAB8_K, rl_policy.L_POINT),
                                 shift_ref=False, w_max=rl_policy.W_MAX)
    else:
        v, w = PPC.pure_pursuit(pose, cen_now, cen_ahead, rl_policy.PP_KV, w_max=rl_policy.W_MAX, xp=jnp)
    return jnp.stack([v, w])


def lab8_sensor(pose, rows, grav, vel, params, cstate):
    """Lab 8 + integral + IMU feedforward + tip guard (lab8_imu.py). params: lab8_imu.N_PARAMS."""
    return lab8_imu.control(pose, rows[0, :6], grav, params, cstate, xp=jnp)


def pp_sensor(pose, rows, grav, vel, params, cstate):
    """Pure pursuit + IMU feedforward + tip guard (pure_pursuit.pure_pursuit_imu).
    params (tau, kv, c_v, c_w, guard)."""
    k = jnp.clip(jnp.round(params[0] / DT).astype(jnp.int32), 1, rows.shape[0] - 1)
    return PPC.pure_pursuit_imu(pose, rows[0, 6:], rows[k, 6:], grav, params, cstate, xp=jnp)


def rl_sensor(layers, obs_version=1, base="none", bounds=(rl_policy.DV, rl_policy.DW)):
    """RL policy (pure or residual) as a sensor controller; layers are fixed (params
    unused); cstate = previous command (v / V_MAX, w / W_MAX). Needs RL_ROWS rows.
    bounds: the residual's (dv, dw) limits, stored in the policy file (rl_policy.bounds)."""
    ahead = jnp.array(rl_policy.LOOKAHEAD)
    dv, dw = float(bounds[0]), float(bounds[1])

    def ctrl(pose, rows, grav, vel, params, cstate):
        bc = base_command(base, pose, rows[0, :6], rows[0, 6:], rows[PP_STEPS, 6:])
        r = rows[ahead, :6]
        if obs_version == 1:
            ob = rl_policy.observe(pose, r, cstate, xp=jnp, base_cmd=bc)
        else:
            ob = rl_policy.observe(pose, r, cstate, xp=jnp, base_cmd=bc, grav=grav, vel=vel)
        v, w = rl_policy.command(rl_policy.mlp(layers, ob, xp=jnp), bc, xp=jnp, dv=dv, dw=dw)
        return v, w, jnp.stack([v / rl_policy.V_MAX, w / rl_policy.W_MAX])

    return ctrl


# name -> (controller, initial state, reference rows needed)
SENSOR_CONTROLLERS = {
    "lab8": (lab8_sensor, lab8_imu.init_state(jnp), 1),
    "pp": (pp_sensor, PPC.init_state(jnp), PP_ROWS),
}
