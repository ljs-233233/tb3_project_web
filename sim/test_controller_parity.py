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
