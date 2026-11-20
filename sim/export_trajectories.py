"""Write a fixed set of reference trajectories to ~/tb3_project/trajectories/.

These files are what the ROS 2 node (Gazebo and the real robot) follows, so
simulation and hardware runs use exactly the same references.

Each file <family>_<NNN>.npz holds:
    ref     float32 [L, 6]  x, y, xdot, ydot, theta, thetadot (robot starts at origin, heading +x)
    dt      control period (s)
    family  trajectory family name

Run:  cd ~/tb3_project/sim && python export_trajectories.py
"""
from pathlib import Path

import numpy as np

from tb3sim.sim import DT_CTRL
from tb3sim.trajectories import FAMILIES, HALF_TRACK, WHEEL_RIM_MAX, make_batch

N_PER_FAMILY = 5
OUT = Path(__file__).resolve().parent.parent / "trajectories"
OUT.mkdir(exist_ok=True)

for i, fam in enumerate(FAMILIES):
    refs, lens = make_batch(fam, N_PER_FAMILY, DT_CTRL, t_max=120.0, seed=300 + i)
    for j in range(N_PER_FAMILY):
        name = f"{fam}_{j:03d}"
        r = refs[j, :lens[j]]
        np.savez_compressed(OUT / f"{name}.npz", ref=r, dt=DT_CTRL, family=fam)
        wheel = (np.hypot(r[:, 2], r[:, 3]) + HALF_TRACK * np.abs(r[:, 5])).max()
        print(f"{name}: {lens[j] * DT_CTRL:5.1f} s, peak wheel speed {wheel / WHEEL_RIM_MAX:4.0%} of limit")
print(f"wrote {len(FAMILIES) * N_PER_FAMILY} files to {OUT}")
