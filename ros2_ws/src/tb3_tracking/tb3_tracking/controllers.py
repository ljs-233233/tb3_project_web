"""Controllers for the ROS node, in plain Python/NumPy (no JAX on the robot side).

Must match sim/tb3sim/controllers.py exactly; sim/test_controller_parity.py
checks this.
"""
import math

V_LIMIT = 0.22


def _clip(x, lim):
    return max(-lim, min(lim, x))


def lab8_point_offset(state, ref, k1, k2, l, shift_ref=False, w_max=2.0):
    """Lab 8 point-offset control (handout eq. 15-21, class turtlebot_control.py).

    state = (x, y, theta); ref = (x_d, y_d, xdot_d, ydot_d, theta_d, thetadot_d).
    shift_ref=False: the class code (offset point tracks the reference).
    shift_ref=True:  offset point tracks the reference's own offset point, so
                     the robot center follows the reference.
    """
    x, y, th = state
    xd, yd, vxd, vyd, thd, wd = ref
    if shift_ref:
        ad = xd + l * math.cos(thd)
        bd = yd + l * math.sin(thd)
        vad = vxd - l * math.sin(thd) * wd
        vbd = vyd + l * math.cos(thd) * wd
    else:
        ad, bd, vad, vbd = xd, yd, vxd, vyd
    a = x + l * math.cos(th)
    b = y + l * math.sin(th)
    ua = vad + k1 * (ad - a)
    ub = vbd + k2 * (bd - b)
    v = math.cos(th) * ua + math.sin(th) * ub
    w = (-math.sin(th) * ua + math.cos(th) * ub) / l
    return _clip(v, V_LIMIT), _clip(w, w_max)
