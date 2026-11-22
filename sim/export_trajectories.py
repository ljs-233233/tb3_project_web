"""Write the shared reference trajectories to ~/tb3_project/trajectories/.

These files are what the ROS 2 node (Gazebo and the real robot) follows, so
simulation and hardware runs use exactly the same references.

    eight.npz  figure-8 (family 'figure8', seed 302, 5th draw), ~24 s, 1.2 m x 1.2 m
    star.npz   random waypoints (family 'random', seed 303, 5th draw), ~75 s, 2.7 m x 1.8 m

(These were figure8_004 and random_004 of the earlier 30-path set; same seeds,
so they regenerate bit-for-bit.)

Each file holds:
    ref     float32 [L, 6]  x, y, xdot, ydot, theta, thetadot (robot starts at origin, heading +x)
    dt      control period (s)
    family  trajectory name

Run:  cd ~/tb3_project/sim && python export_trajectories.py
"""
from pathlib import Path

import numpy as np

from tb3sim.sim import DT_CTRL
from tb3sim.trajectories import HALF_TRACK, WHEEL_RIM_MAX, make_batch

TRAJECTORIES = {          # name: (family, seed, which draw)
    "eight": ("figure8", 302, 4),
    "star": ("random", 303, 4),
}
OUT = Path(__file__).resolve().parent.parent / "trajectories"
OUT.mkdir(exist_ok=True)

for name, (family, seed, idx) in TRAJECTORIES.items():
    refs, lens = make_batch(family, idx + 1, DT_CTRL, t_max=120.0, seed=seed)
    r = refs[idx, :lens[idx]]
    np.savez_compressed(OUT / f"{name}.npz", ref=r, dt=DT_CTRL, family=name)
    wheel = (np.hypot(r[:, 2], r[:, 3]) + HALF_TRACK * np.abs(r[:, 5])).max()
    size = r[:, :2].max(0) - r[:, :2].min(0)
    print(f"{name}: {len(r) * DT_CTRL:5.1f} s, {size[0]:.1f} m x {size[1]:.1f} m, "
          f"peak wheel speed {wheel / WHEEL_RIM_MAX:4.0%} of limit")
