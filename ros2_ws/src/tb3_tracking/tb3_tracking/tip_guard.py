"""Tip-over sensing from the IMU, and a command limiter that keeps the Burger upright.

Same code in the simulation (xp = jax.numpy) and in the ROS node (xp = numpy).

Why the Burger tips: it stands on its two wheels and a rear ball caster, so its
support is a triangle: wheel contacts (0, +-B) and caster (CASTER_X, 0), robot
frame (x forward, y left), origin on the ground under the wheel axle. The
center of mass is COM_X behind the axle and COM_Z above the ground. Gravity plus
the robot's own acceleration act along f = G * grav - a (grav = IMU gravity
direction, a = acceleration of the robot). The line through the center of mass
along f hits the ground at the "tipping point" p. The robot stays on its three
contacts while p is inside the triangle; once p crosses the front edge (the
wheel axle line) it pitches forward onto its nose (there is no front caster).

    nose-down slope theta, constant speed:   p_x = COM_X + COM_Z tan(theta)
        -> tips at tan(theta) = -COM_X / COM_Z: 18 deg (17.5 in MuJoCo)
    braking (a_x < 0) pushes p forward:      p_x = COM_X + COM_Z (G sin(theta) - a_x) / (G cos(theta))
        -> on a 15 deg downhill the Burger may brake at only ~0.4 m/s^2
           (MuJoCo: an abrupt stop from 0.2 m/s flips it on any downhill >= 12 deg)

margin(): signed distance (m) from p to the nearest edge of the triangle
(< 0: tipping), from the IMU alone or with a planned acceleration.

limit(): applied to a controller's command every control step (20 Hz).
    forward / backward: the change of v from the previous command is bounded so
        that a_x = (v - v_prev) / DT keeps p at least MARGIN inside the front
        (axle) and back (caster) edges. Downhill this means gentle braking; if
        the slope alone already puts p within MARGIN of the edge (beyond ~16.5
        deg nose-down), it refuses to brake at all (and asks for a little
        acceleration, which tips the robot back onto its caster).
    sideways: |turn rate| is bounded so the centripetal acceleration v * w keeps
        p inside the side edges (never binds below ~25 deg of roll).
Only the IMU and the previous command are needed; the terrain is never seen.
"""
import numpy as np

G = 9.81
COM_X = -0.0305        # m: center of mass relative to the wheel axle (behind = negative), MuJoCo model
COM_Z = 0.0928         # m: center of mass above the ground
CASTER_X = -0.081      # m: rear caster contact
B = 0.08               # m: half the wheel track
MARGIN = 0.003         # m kept between the tipping point and the support edges
DT = 0.05              # s: control period
V_MAX = 0.22
W_MAX = 2.0
_SIDE = abs(CASTER_X) / float(np.hypot(B, CASTER_X))    # perpendicular / along-x distance to a side edge


def tipping_point(grav, a_x=0.0, a_y=0.0, xp=np):
    """(p_x, p_y): where the center of mass presses on the ground plane, robot frame (m).
    grav: unit gravity direction in the robot frame (flat: (0, 0, -1)); a_x, a_y:
    the robot's acceleration forward / to the left (m/s^2)."""
    nz = xp.maximum(-G * grav[2], 0.5)                   # normal part of gravity (> 0 unless upside down)
    k = COM_Z / nz
    return COM_X + k * (G * grav[0] - a_x), k * (G * grav[1] - a_y)


def margin(grav, a_x=0.0, a_y=0.0, xp=np):
    """Signed distance (m) from the tipping point to the nearest support edge; < 0 = tipping over."""
    px, py = tipping_point(grav, a_x, a_y, xp)
    front = -px
    back = px - CASTER_X
    side = (B * (1.0 - px / CASTER_X) - xp.abs(py)) * _SIDE
    return xp.minimum(xp.minimum(front, back), side)


def limit(v, w, v_prev, grav, xp=np, margin_m=MARGIN):
    """Tip-safe version of the command (v, w), given the previous command v_prev and
    the IMU gravity direction grav. Returns (v, w)."""
    nz = xp.maximum(-G * grav[2], 0.5)
    a_lo = G * grav[0] - (-margin_m - COM_X) * nz / COM_Z            # front edge: least acceleration
    a_hi = G * grav[0] + (COM_X - CASTER_X - margin_m) * nz / COM_Z  # back edge: most acceleration
    lo = v_prev + a_lo * DT
    hi = xp.maximum(v_prev + a_hi * DT, lo)
    v = xp.clip(xp.clip(v, lo, hi), -V_MAX, V_MAX)
    # sideways: |G g_y - v w| <= half-width of the triangle at p_x (less the margin), scaled
    px, _ = tipping_point(grav, (v - v_prev) / DT, 0.0, xp)
    half = xp.maximum(B * (1.0 - px / CASTER_X) - margin_m / _SIDE, 0.0)
    y = half * nz / COM_Z
    vw = xp.clip(v * w, G * grav[1] - y, G * grav[1] + y)
    w = xp.where(xp.abs(v) > 1e-3, vw / xp.where(xp.abs(v) > 1e-3, v, 1.0), w)
    return v, xp.clip(w, -W_MAX, W_MAX)
