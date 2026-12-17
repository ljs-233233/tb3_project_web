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


# Lab 8 and pure pursuit tuned with Optuna on the v3 RL training data and score
# (sim/tune_classical.py -> results/tuned_classical.json; sim/test_node_offline.py
# checks these numbers are the ones in that file).
LAB8_TUNED = dict(k_fwd=8.56950967734843, k_side=8.384673365761715, preview=0.0011358459270616522)
PP_TUNED = dict(tau=0.31708019789032704, kv=12.737225759981074, ld_min=0.020482094088449924)


def lab8_tuned(state, ref, k_fwd, k_side, l, w_max=2.0):
    """Lab 8 (class code, offset point tracks the reference) with separate gains on the
    error along the robot heading (k_fwd) and across it (k_side); = sim/tune_classical.py
    lab8_tuned. With k_fwd = k_side = k it is exactly lab8_point_offset(k, k).
    ref: the reference row to aim at (the node samples it `preview` s ahead)."""
    x, y, th = state
    xd, yd, vxd, vyd = ref[0], ref[1], ref[2], ref[3]
    c, s = math.cos(th), math.sin(th)
    ex, ey = xd - (x + l * c), yd - (y + l * s)
    v = c * vxd + s * vyd + k_fwd * (c * ex + s * ey)
    w = (-s * vxd + c * vyd + k_side * (-s * ex + c * ey)) / l
    return _clip(v, V_LIMIT), _clip(w, w_max)
