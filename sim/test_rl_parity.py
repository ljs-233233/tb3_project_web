"""Checks the ROS node runs the RL policy exactly as it was trained.

1. Observation + network: NumPy (ROS node) vs JAX (training) on random inputs.
2. Lookahead: the node's Reference.sample(t + k dt) vs the padded table the
   simulation indexes, on the four shared trajectories.

Run:  cd ~/tb3_project/sim && source ../.venv-sim/bin/activate && python test_rl_parity.py
"""
import jax
import jax.numpy as jnp
import numpy as np

from tb3sim.rl import P, SETTLE, pad
from tb3sim.trajectories import ROOT, SHARED, TRAJ_DIR, load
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
print(f"1. policy NumPy vs JAX, 2000 random cases: max action difference {worst:.2e}")
ok1 = worst < 1e-9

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
print("PASS" if ok1 and ok2 else "FAIL")
