"""Draw a tracking run over its ideal trajectory, and save it as a GIF.

Used live by the live_plot node (tb3_tracking/live_plot.py) and offline on a
log the track node wrote (no ROS needed):

    ros2 run tb3_tracking plot_run ~/tb3_project/runs/real/eight_lab8_20261123-101500.csv
    python plot_run.py runs/real/eight_lab8_....csv --speed 2 --out eight.gif

What is drawn
    dashed gray   the ideal trajectory (where the tracked point should go)
    red           path of the tracked point (0.10 m ahead of the robot for
                  lab8 / rl, the robot center for lab8_shift)
    blue, faint   path of the robot center
    robot         Burger footprint at its current pose, with its heading
    black ring    where the reference says the tracked point should be now,
                  joined to the tracked point by the error line
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

ROBOT_RADIUS = 0.07          # m, drawn footprint (the Burger is ~0.14 m wide)
FIELDS = ("t", "x", "y", "th", "px", "py", "rx", "ry")


def setup_backend(show):
    """Pick a matplotlib backend before pyplot is imported. Returns whether a
    window can be shown (no display -> draw off-screen, GIF only)."""
    import matplotlib
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) or os.name == "nt"
    if not (show and has_display):
        matplotlib.use("Agg")
        return False
    return True


def empty_run():
    return {k: [] for k in FIELDS}


def as_arrays(run):
    return {k: np.asarray(v, float) for k, v in run.items()}


class RunFigure:
    """One figure: the ideal path drawn once, then draw(run, i) shows the run up to sample i."""

    def __init__(self, path_xy, title="", margin=0.25):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle

        self.path = np.asarray(path_xy, float)
        self.fig, self.ax = plt.subplots(figsize=(6.4, 6.4), dpi=90)
        ax = self.ax
        ax.plot(self.path[:, 0], self.path[:, 1], "--", color="0.55", lw=1.6, label="ideal trajectory", zorder=1)
        ax.plot(*self.path[0], "o", color="0.4", ms=6, zorder=2)
        ax.plot(*self.path[-1], "s", color="0.4", ms=6, zorder=2)
        self.center_line, = ax.plot([], [], color="C0", lw=1.0, alpha=0.45, label="robot center", zorder=3)
        self.point_line, = ax.plot([], [], color="C3", lw=1.8, label="tracked point", zorder=4)
        self.err_line, = ax.plot([], [], color="k", lw=1.0, zorder=6)
        self.ref_dot, = ax.plot([], [], "o", mfc="none", mec="k", mew=1.6, ms=9, label="reference now", zorder=6)
        self.body = Circle((0, 0), ROBOT_RADIUS, fc="C0", ec="C0", alpha=0.25, lw=1.5, zorder=5)
        ax.add_patch(self.body)
        self.heading, = ax.plot([], [], color="C0", lw=2.0, zorder=5)
        self.pt_dot, = ax.plot([], [], "o", color="C3", ms=5, zorder=7)
        self.text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", family="monospace", fontsize=9,
                            bbox=dict(fc="white", ec="0.8", alpha=0.85))
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("x (m, odom)")
        ax.set_ylabel("y (m, odom)")
        ax.set_title(title, fontsize=10)
        ax.legend(loc="lower right", fontsize=8, framealpha=0.85)
        self.margin = margin
        self.lims = np.array([self.path.min(0) - margin, self.path.max(0) + margin])   # [[xmin, ymin], [xmax, ymax]]
        self._apply_lims()
        self.fig.tight_layout()

    def _apply_lims(self):
        (x0, y0), (x1, y1) = self.lims
        half = max(x1 - x0, y1 - y0) / 2           # square view, so the path keeps its shape
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        self.ax.set_xlim(cx - half, cx + half)
        self.ax.set_ylim(cy - half, cy + half)

    def fit(self, run):
        """Grow the view so the whole run fits (a robot far off the path stays visible)."""
        pts = np.concatenate([np.stack([run["x"], run["y"]], 1), np.stack([run["px"], run["py"]], 1)])
        if len(pts):
            lo, hi = pts.min(0) - self.margin, pts.max(0) + self.margin
            new = np.array([np.minimum(self.lims[0], lo), np.maximum(self.lims[1], hi)])
            if not np.allclose(new, self.lims):
                self.lims = new
                self._apply_lims()

    def draw(self, run, i):
        """run: dict of arrays (FIELDS); show it up to and including sample i."""
        n = i + 1
        x, y, th = run["x"][i], run["y"][i], run["th"][i]
        px, py, rx, ry = run["px"][i], run["py"][i], run["rx"][i], run["ry"][i]
        self.center_line.set_data(run["x"][:n], run["y"][:n])
        self.point_line.set_data(run["px"][:n], run["py"][:n])
        self.body.center = (x, y)
        self.heading.set_data([x, x + 1.6 * ROBOT_RADIUS * math.cos(th)], [y, y + 1.6 * ROBOT_RADIUS * math.sin(th)])
        self.pt_dot.set_data([px], [py])
        self.ref_dot.set_data([rx], [ry])
        self.err_line.set_data([px, rx], [py, ry])
        err = np.hypot(run["px"][:n] - run["rx"][:n], run["py"][:n] - run["ry"][:n])
        self.text.set_text(f"t     {run['t'][i] - run['t'][0]:6.1f} s\n"
                           f"error {err[-1] * 100:6.2f} cm\n"
                           f"RMS   {np.sqrt(np.mean(err ** 2)) * 100:6.2f} cm\n"
                           f"max   {err.max() * 100:6.2f} cm")


def save_gif(path_xy, run, out, title="", fps=10.0, speed=1.0, hold_s=2.0, log=print):
    """Write the run as a GIF that plays at `speed` x real time (1 = real time),
    with `fps` frames per second, holding the last frame for hold_s seconds."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    run = as_arrays(run)
    if len(run["t"]) == 0:
        log("No samples recorded: no GIF written.")
        return None
    t = run["t"] - run["t"][0]
    frame_t = np.arange(0.0, t[-1] + 1e-9, speed / fps)
    idx = np.searchsorted(t, frame_t, side="right") - 1
    idx = np.concatenate([np.clip(idx, 0, len(t) - 1), np.full(int(hold_s * fps), len(t) - 1)])
    rf = RunFigure(path_xy, title)
    rf.fit(run)
    anim = FuncAnimation(rf.fig, lambda k: rf.draw(run, idx[k]), frames=len(idx), blit=False)
    out = Path(out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    log(f"Writing {len(idx)} frames ({t[-1]:.1f} s of run at {speed:g}x, {fps:g} fps) to {out} ...")
    anim.save(str(out), writer=PillowWriter(fps=fps))
    plt.close(rf.fig)
    log(f"Saved {out}")
    return out


def load_log(csv_path):
    """A track-node log (<run>.csv + <run>.json) -> (ideal path [N,2], run dict, title)."""
    csv_path = Path(csv_path).expanduser()
    a = np.genfromtxt(csv_path, delimiter=",", names=True)
    summary_path = csv_path.with_suffix(".json")
    s = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    controller = s.get("controller", "lab8")
    l = 0.0 if controller == "lab8_shift" else float(s.get("offset_l") or 0.10)
    x, y, th = a["x"], a["y"], a["theta"]
    run = dict(t=a["t"], x=x, y=y, th=th, px=x + l * np.cos(th), py=y + l * np.sin(th), rx=a["x_d"], ry=a["y_d"])
    path = np.stack([a["x_d"], a["y_d"]], 1)      # the reference over the whole run = the ideal path
    title = f"{Path(s.get('trajectory', csv_path.stem)).stem} / {controller}  ({csv_path.stem})"
    return path, run, title


def main(argv=None):
    ap = argparse.ArgumentParser(description="Animate a track-node log over its ideal trajectory and save a GIF.")
    ap.add_argument("csv", help="log written by the track node (<run>.csv; the <run>.json next to it is read too)")
    ap.add_argument("--out", help="GIF path (default: next to the CSV, same name)")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed, 1 = real time")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--show", action="store_true", help="also show the final frame in a window")
    args = ap.parse_args(argv)
    setup_backend(args.show)
    path, run, title = load_log(args.csv)
    save_gif(path, run, args.out or Path(args.csv).with_suffix(".gif"), title, fps=args.fps, speed=args.speed)
    if args.show:
        import matplotlib.pyplot as plt
        rf = RunFigure(path, title)
        run = as_arrays(run)
        rf.fit(run)
        rf.draw(run, len(run["t"]) - 1)
        plt.show()


if __name__ == "__main__":
    main()
