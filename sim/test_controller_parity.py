"""Check that the ROS node's NumPy controller equals the simulation's JAX one.

Run:  cd ~/tb3_project/sim && python test_controller_parity.py
"""
import sys
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ros2_ws" / "src" / "tb3_tracking"))

from tb3sim.controllers import lab8_point_offset as jax_ctrl          # noqa: E402
from tb3_tracking.controllers import lab8_point_offset as ros_ctrl    # noqa: E402

rng = np.random.default_rng(0)
worst = 0.0
for _ in range(2000):
    state = rng.uniform([-2, -2, -np.pi], [2, 2, np.pi])
    ref = rng.uniform([-2, -2, -0.3, -0.3, -np.pi, -3], [2, 2, 0.3, 0.3, np.pi, 3])
    k1, k2 = rng.uniform(0.1, 8, 2)
    l = rng.uniform(0.02, 0.3)
    shift = bool(rng.integers(2))
    w_max = rng.choice([2.0, 2.84])
    a = np.array(jax_ctrl(state, ref, (k1, k2, l), shift_ref=shift, w_max=w_max), float)
    b = np.array(ros_ctrl(state, ref, k1, k2, l, shift_ref=shift, w_max=w_max), float)
    worst = max(worst, np.abs(a - b).max())
print(f"max |JAX - NumPy| over 2000 random cases: {worst:.2e}")
assert worst < 1e-9, "controllers differ!"
print("PASS")

# ---- terrain controller: one source (ros2_ws/.../lab8_imu.py), NumPy (robot) vs JAX (simulation)
import jax.numpy as jnp  # noqa: E402
from tb3_tracking import lab8_imu  # noqa: E402
from tb3sim.sim import gravity_body as sim_gravity  # noqa: E402

worst_l8 = worst_def = worst_g = 0.0
jl8 = jax.jit(lambda *a: lab8_imu.control(*a, xp=jnp))
for _ in range(300):
    pose = rng.uniform([-2, -2, -np.pi], [2, 2, np.pi])
    ref = rng.uniform([-2, -2, -0.3, -0.3, -np.pi, -3], [2, 2, 0.3, 0.3, np.pi, 3])
    g = rng.normal(size=3) * [0.2, 0.2, 0.0] + [0, 0, -1]
    p = np.array([*rng.uniform(0.3, 6, 2), rng.uniform(0, 4), rng.uniform(0.005, 0.2), *rng.uniform(-3, 3, 2),
                  float(rng.integers(2))])                                 # last: tip guard on / off
    st = np.array([*rng.uniform(-0.05, 0.05, 2), rng.uniform(-0.22, 0.22)])
    a = np.array(lab8_imu.control(pose, ref, g, p, st)[:2])
    b = np.array([float(x) for x in jl8(pose, ref, g, p, st)[:2]])
    worst_l8 = max(worst_l8, np.abs(a - b).max())
    # with default gains (no integral, no IMU, no guard) it is exactly the class Lab 8
    d = np.array(lab8_imu.control(pose, ref, g, np.array(lab8_imu.DEFAULT), st)[:2])
    e = np.array(ros_ctrl(pose, ref, 1.0, 1.0, 0.10, shift_ref=False, w_max=2.0))
    worst_def = max(worst_def, np.abs(d - e).max())
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    worst_g = max(worst_g, np.abs(lab8_imu.gravity_body(q) - np.asarray(sim_gravity(jnp.asarray(q)))).max())
print(f"lab8_imu NumPy vs JAX: {worst_l8:.2e}; lab8_imu(defaults) vs class Lab 8: {worst_def:.2e}; "
      f"IMU gravity (node vs simulator): {worst_g:.2e}")
assert max(worst_l8, worst_def, worst_g) < 1e-9, "terrain controller differs!"
print("PASS (terrain controller)")

# ---- pure pursuit + IMU (pure_pursuit.pure_pursuit_imu): NumPy (robot) vs JAX (simulation wrapper)
from tb3_tracking import pure_pursuit as PPC  # noqa: E402
from tb3sim.controllers import pp_sensor  # noqa: E402

worst_pp = worst_ppdef = 0.0
for _ in range(300):
    pose = rng.uniform([-2, -2, -np.pi], [2, 2, np.pi])
    rows = np.concatenate([rng.uniform(-2, 2, (21, 4)), rng.uniform(-3, 3, (21, 2)),
                           rng.uniform(-2, 2, (21, 4)), rng.uniform(-3, 3, (21, 2))], 1)
    grav = rng.normal(size=3) * 0.2 + [0, 0, -1]
    params = np.array([rng.choice(np.arange(1, 21)) * 0.05, rng.uniform(0.5, 12), rng.uniform(-0.3, 0.3),
                       rng.uniform(-3, 3), float(rng.integers(2))])
    st = rng.uniform(-0.22, 0.22, 1)
    k = int(round(params[0] / 0.05))
    a = np.array(PPC.pure_pursuit_imu(pose, rows[0, 6:], rows[k, 6:], grav, params, st)[:2], float)
    v, w, _ = pp_sensor(jnp.asarray(pose), jnp.asarray(rows), jnp.asarray(grav), None, jnp.asarray(params),
                        jnp.asarray(st))
    worst_pp = max(worst_pp, float(np.abs(a - np.array([v, w])).max()))
    d = np.array(PPC.pure_pursuit_imu(pose, rows[0, 6:], rows[8, 6:], grav, PPC.DEFAULT, st)[:2], float)
    e = np.array(PPC.pure_pursuit(pose, rows[0, 6:], rows[8, 6:], PPC.KV), float)
    worst_ppdef = max(worst_ppdef, float(np.abs(d - e).max()))
print(f"pp_imu NumPy vs JAX: {worst_pp:.2e}; pp_imu(defaults) vs pure pursuit: {worst_ppdef:.2e}")
assert max(worst_pp, worst_ppdef) < 1e-9, "pure pursuit + IMU differs!"
print("PASS (pure pursuit + IMU)")

# ---- tip guard (tip_guard.py): physics checks + NumPy vs JAX
from tb3_tracking import tip_guard as TG  # noqa: E402

th = np.arctan(-TG.COM_X / TG.COM_Z)                       # static forward tip angle
on_edge = np.array([np.sin(th), 0.0, -np.cos(th)])
assert abs(TG.margin(on_edge)) < 1e-12, "static tip angle: tipping point must sit on the axle line"
flat = np.array([0.0, 0.0, -1.0])
assert abs(TG.margin(flat) - min(-TG.COM_X, TG.COM_X - TG.CASTER_X,
                                 (TG.B * (1 - TG.COM_X / TG.CASTER_X)) * TG._SIDE)) < 1e-12
s15 = np.radians(15.0)
down15 = np.array([np.sin(s15), 0.0, -np.cos(s15)])
v, w = TG.limit(0.0, 0.0, 0.2, down15)                      # full stop from 0.2 m/s on a 15 deg downhill
a = (v - 0.2) / TG.DT
assert -0.5 < a < 0, f"15 deg downhill: braking must be gentle, got {a:.2f} m/s^2"
assert TG.margin(down15, a_x=a) >= TG.MARGIN - 1e-9
v, w = TG.limit(0.0, 0.0, 0.2, flat)                        # flat: hard braking allowed
assert (v - 0.2) / TG.DT < -2.0
worst_tg = 0.0
jl = jax.jit(lambda *a: TG.limit(*a, xp=jnp))
for _ in range(300):
    g = rng.normal(size=3) * [0.3, 0.3, 0.0] + [0, 0, -1]
    g /= np.linalg.norm(g)
    v0, w0, vp = rng.uniform(-0.22, 0.22), rng.uniform(-2, 2), rng.uniform(-0.22, 0.22)
    a = np.array(TG.limit(v0, w0, vp, g))
    b = np.array([float(x) for x in jl(v0, w0, vp, g)])
    worst_tg = max(worst_tg, np.abs(a - b).max())
print(f"tip guard NumPy vs JAX: {worst_tg:.2e}; static tip angle {np.degrees(th):.1f} deg; "
      f"15 deg downhill stop limited to {(TG.limit(0.0, 0.0, 0.2, down15)[0] - 0.2) / TG.DT:.2f} m/s^2")
assert worst_tg < 1e-9
print("PASS (tip guard)")
