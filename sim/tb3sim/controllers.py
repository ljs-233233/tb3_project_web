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
from tb3_tracking import pure_pursuit as PPC          # noqa: E402  (shared with the ROS node)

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
