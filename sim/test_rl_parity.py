"""Checks the ROS node runs the RL policy exactly as it was trained.

1. Observation + network: NumPy (ROS node) vs JAX (training) on random inputs,
   for pure RL and for residual policies (base command in, bounded correction out).
2. Lookahead: the node's Reference.sample(t + k dt) vs the padded table the
   simulation indexes, on the four shared trajectories.
3. Pure pursuit: NumPy vs JAX, and the node's center reference (any start pose)
   vs the simulation's table, on the four shared trajectories.

Run:  cd ~/tb3_project/sim && source ../.venv-sim/bin/activate && python test_rl_parity.py
"""
import jax
import jax.numpy as jnp
import numpy as np

from tb3sim.rl import P, SETTLE, center_refs, pad
from tb3sim.trajectories import ROOT, SHARED, TRAJ_DIR, load
from tb3_tracking import pure_pursuit as PPC
from tb3_tracking.reference import Reference

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
path = ROOT / "policies" / "rl_pure.npz"
if path.exists():
    layers = P.load(path)
else:                                             # no trained policy yet: random weights
    sizes = [P.OBS_DIM, 256, 256, 2]
    layers = [(rng.normal(size=(m, n)) / np.sqrt(m), rng.normal(size=n) * 0.1) for m, n in zip(sizes[:-1], sizes[1:])]
jlayers = [(jnp.asarray(W), jnp.asarray(b)) for W, b in layers]

worst = 0.0
for _ in range(2000):
    pose = rng.uniform([-2, -2, -np.pi], [2, 2, np.pi])
    rows = np.concatenate([rng.uniform(-2, 2, (len(P.LOOKAHEAD), 4)), rng.uniform(-3, 3, (len(P.LOOKAHEAD), 2))], 1)
    prev = rng.uniform(-1, 1, 2)
    a_np = np.clip(P.mlp(layers, P.observe(pose, rows, prev)), -1, 1)
    a_jx = jnp.clip(P.mlp(jlayers, P.observe(jnp.asarray(pose), jnp.asarray(rows), jnp.asarray(prev), xp=jnp), xp=jnp), -1, 1)
    worst = max(worst, float(np.abs(a_np - np.asarray(a_jx)).max()))
res_layers = [(rng.normal(size=(m, n)) / np.sqrt(m), rng.normal(size=n) * 0.1)
              for m, n in zip([P.obs_dim("lab8"), 64, 64], [64, 64, 2])]
jres = [(jnp.asarray(W), jnp.asarray(b)) for W, b in res_layers]
for _ in range(2000):                              # residual: base command in, bounded correction out
    pose = rng.uniform([-2, -2, -np.pi], [2, 2, np.pi])
    rows = np.concatenate([rng.uniform(-2, 2, (len(P.LOOKAHEAD), 4)), rng.uniform(-3, 3, (len(P.LOOKAHEAD), 2))], 1)
    prev, bc = rng.uniform(-1, 1, 2), rng.uniform([-0.22, -2.0], [0.22, 2.0])
    c_np = np.array(P.command(P.mlp(res_layers, P.observe(pose, rows, prev, base_cmd=bc)), bc))
    c_jx = np.array(P.command(P.mlp(jres, P.observe(jnp.asarray(pose), jnp.asarray(rows), jnp.asarray(prev), xp=jnp,
                                                    base_cmd=jnp.asarray(bc)), xp=jnp), jnp.asarray(bc), xp=jnp))
    worst = max(worst, float(np.abs(c_np - c_jx).max()))
    assert abs(c_np[0] - bc[0]) <= P.DV + 1e-12 and abs(c_np[1] - bc[1]) <= P.DW + 1e-12
print(f"1. policy NumPy vs JAX, 2000 random cases each (pure, residual): max difference {worst:.2e}")
ok1 = worst < 1e-9

# observation version 2 (terrain policies: + IMU gravity direction + odom v, w), random weights
sizes = [P.obs_dim("none", 2), 64, 64, 2]
l2 = [(rng.normal(size=(m, n)) / np.sqrt(m), rng.normal(size=n) * 0.1) for m, n in zip(sizes[:-1], sizes[1:])]
j2 = [(jnp.asarray(W), jnp.asarray(b)) for W, b in l2]
worst2 = 0.0
for _ in range(500):
    pose = rng.uniform([-2, -2, -np.pi], [2, 2, np.pi])
    rows = np.concatenate([rng.uniform(-2, 2, (len(P.LOOKAHEAD), 4)), rng.uniform(-3, 3, (len(P.LOOKAHEAD), 2))], 1)
    prev, grav, vel = rng.uniform(-1, 1, 2), rng.normal(size=3) * 0.2 + [0, 0, -1], rng.uniform(-0.2, 0.2, 2)
    a_np = np.clip(P.mlp(l2, P.observe(pose, rows, prev, grav=grav, vel=vel)), -1, 1)
    a_jx = jnp.clip(P.mlp(j2, P.observe(jnp.asarray(pose), jnp.asarray(rows), jnp.asarray(prev), xp=jnp,
                                       grav=jnp.asarray(grav), vel=jnp.asarray(vel)), xp=jnp), -1, 1)
    worst2 = max(worst2, float(np.abs(a_np - np.asarray(a_jx)).max()))
print(f"1b. observation v2 (IMU + odom) NumPy vs JAX, 500 random cases: max action difference {worst2:.2e}")
ok1 = ok1 and worst2 < 1e-9

# residual on pure pursuit with observation v2 (terrain residual): the node's Policy class
# (NumPy) vs the simulation's rl_sensor (JAX), base command computed by each side itself
import tempfile  # noqa: E402
from tb3sim.controllers import PP_STEPS, RL_ROWS, rl_sensor  # noqa: E402
sizes = [P.obs_dim("pp", 2), 64, 64, 2]
l3 = [(rng.normal(size=(m, n)) / np.sqrt(m), rng.normal(size=n) * 0.1) for m, n in zip(sizes[:-1], sizes[1:])]
with tempfile.TemporaryDirectory() as td:
    P.save(f"{td}/p.npz", l3, base="pp", obs_version=2, imu=1)
    pol = P.Policy(f"{td}/p.npz")
assert pol.base == "pp" and pol.version == 2
ctrl = rl_sensor([(jnp.asarray(W), jnp.asarray(b)) for W, b in pol.layers], 2, "pp")
worst3 = 0.0
for _ in range(300):
    pose = rng.uniform([-2, -2, -np.pi], [2, 2, np.pi])
    rows = np.concatenate([rng.uniform(-2, 2, (RL_ROWS, 4)), rng.uniform(-3, 3, (RL_ROWS, 2)),
                           rng.uniform(-2, 2, (RL_ROWS, 4)), rng.uniform(-3, 3, (RL_ROWS, 2))], 1)
    prev, grav, vel = rng.uniform(-1, 1, 2), rng.normal(size=3) * 0.2 + [0, 0, -1], rng.uniform(-0.2, 0.2, 2)
    pol.prev = prev.copy()
    base = PPC.pure_pursuit(pose, rows[0, 6:], rows[PP_STEPS, 6:], P.PP_KV, w_max=P.W_MAX)
    a = np.array(pol(pose, rows[list(P.LOOKAHEAD), :6], base, grav=grav, vel=vel))
    v, w, _ = ctrl(jnp.asarray(pose), jnp.asarray(rows), jnp.asarray(grav), jnp.asarray(vel), None, jnp.asarray(prev))
    worst3 = max(worst3, float(np.abs(a - np.array([v, w])).max()))
print(f"1c. residual-on-pp v2 policy, node Policy vs simulation rl_sensor, 300 cases: max difference {worst3:.2e}")
ok1 = ok1 and worst3 < 1e-9

worst = 0.0
for name in SHARED:
    ref = load(name)
    T = len(ref) + int(SETTLE / P.DT) + max(P.LOOKAHEAD)
    table = pad(ref, T).astype(float)
    node = Reference(TRAJ_DIR / f"{name}.npz")
    for i in range(0, len(ref) + int(SETTLE / P.DT)):
        a = np.array([node.sample(i * P.DT + k * P.DT)[0] for k in P.LOOKAHEAD])
        b = table[np.minimum(i + np.array(P.LOOKAHEAD), T - 1)]
        worst = max(worst, float(np.abs(a - b).max()))
print(f"2. lookahead ROS node vs simulation table: max difference {worst:.2e}")
ok2 = worst < 1e-4

worst = 0.0
for _ in range(2000):
    pose = rng.uniform([-2, -2, -np.pi], [2, 2, np.pi])
    c0, c1 = rng.uniform([-2, -2, -0.3, -0.3, -np.pi, -3], [2, 2, 0.3, 0.3, np.pi, 3], (2, 6))
    kv = rng.uniform(0, 8)
    a = np.array(PPC.pure_pursuit(pose, c0, c1, kv), float)
    b = np.array(PPC.pure_pursuit(jnp.asarray(pose), jnp.asarray(c0), jnp.asarray(c1), kv, xp=jnp), float)
    worst = max(worst, float(np.abs(a - b).max()))
print(f"3a. pure pursuit NumPy vs JAX, 2000 random cases: max difference {worst:.2e}")
ok3 = worst < 1e-9
worst = 0.0
for name in SHARED:
    ref = load(name)
    T = len(ref) + int(SETTLE / P.DT) + max(P.LOOKAHEAD)
    table = center_refs(pad(ref, T)[None], np.array([len(ref)]))[0].astype(float)
    node = Reference(TRAJ_DIR / f"{name}.npz", center_l=P.L_POINT)
    x0, y0, th0 = rng.uniform([-3, -3, -np.pi], [3, 3, np.pi])
    node.set_origin((x0, y0, th0))                 # the node places the path at the robot
    c, s = np.cos(th0), np.sin(th0)
    for i in range(T):
        row = np.array(node.sample(i * P.DT, center=True)[0])
        x, y = row[0] - x0, row[1] - y0             # back to the file frame
        vx, vy = row[2], row[3]
        back = np.array([c * x + s * y, -s * x + c * y, c * vx + s * vy, -s * vx + c * vy, row[4] - th0, row[5]])
        worst = max(worst, float(np.abs(back - table[i]).max()))
    # the center reference really puts the tracked point on the reference
    pt = table[:len(ref), :2] + P.L_POINT * np.stack([np.cos(table[:len(ref), 4]), np.sin(table[:len(ref), 4])], 1)
    worst = max(worst, float(np.abs(pt - ref[:, :2]).max()))
print(f"3b. center reference ROS node (rotated start) vs simulation table: max difference {worst:.2e}")
ok3 &= worst < 1e-4
print("PASS" if ok1 and ok2 and ok3 else "FAIL")
