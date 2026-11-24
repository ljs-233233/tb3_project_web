"""Load a reference trajectory file and sample it in the odom frame."""
import math
import os
from pathlib import Path

import numpy as np

from tb3_tracking.pure_pursuit import center_reference

DEFAULT_DIR = Path(os.environ.get("TB3_PROJECT", Path.home() / "tb3_project")) / "trajectories"


def find_trajectory(name_or_path, directory=""):
    p = Path(os.path.expanduser(name_or_path))
    if p.suffix == ".npz" and p.exists():
        return p
    d = Path(os.path.expanduser(directory)) if directory else DEFAULT_DIR
    p = d / f"{name_or_path}.npz"
    if not p.exists():
        available = sorted(f.stem for f in d.glob("*.npz")) if d.exists() else []
        raise FileNotFoundError(f"{p} not found. Available: {', '.join(available) or 'none'}")
    return p


class Reference:
    """Reference trajectory placed so its start sits at `origin` = (x0, y0, yaw0)
    in the odom frame (files are stored starting at (0, 0) heading +x).

    center_l: if set, also build the center reference for an offset point center_l
    ahead (what pure pursuit follows); sample it with sample(t, center=True)."""

    def __init__(self, path, center_l=None):
        data = np.load(path)
        self.ref = data["ref"].astype(float)          # [L, 6]
        self.dt = float(data["dt"])
        self.family = str(data["family"])
        self.duration = (len(self.ref) - 1) * self.dt
        self.center_l = center_l
        self.set_origin((0.0, 0.0, 0.0))

    def set_origin(self, origin):
        x0, y0, th0 = origin
        c, s = math.cos(th0), math.sin(th0)
        r = self.ref.copy()
        r[:, 0] = x0 + c * self.ref[:, 0] - s * self.ref[:, 1]
        r[:, 1] = y0 + s * self.ref[:, 0] + c * self.ref[:, 1]
        r[:, 2] = c * self.ref[:, 2] - s * self.ref[:, 3]
        r[:, 3] = s * self.ref[:, 2] + c * self.ref[:, 3]
        r[:, 4] = self.ref[:, 4] + th0
        self.world = r
        self.center = center_reference(r, self.center_l, self.dt) if self.center_l else None

    def sample(self, t, center=False):
        """(x_d, y_d, xdot_d, ydot_d, theta_d, thetadot_d), finished.
        Past the end: hold the last point with zero velocity (same as the
        simulation's padded table, so both see identical references)."""
        table = self.center if center else self.world
        if table is None:
            raise ValueError("no center reference: create Reference(path, center_l=...)")
        f = max(t / self.dt, 0.0)
        L = len(table)
        hold = table[-1].copy()
        hold[[2, 3, 5]] = 0.0
        if f >= L:
            return tuple(hold), True
        i = int(f)
        a = f - i
        nxt = table[i + 1] if i + 1 < L else hold
        row = (1 - a) * table[i] + a * nxt
        return tuple(row), f >= L - 1
