"""One GIF per shared trajectory, the four tracking methods side by side (MuJoCo).

    Lab 8 | pure pursuit | RL residual on Lab 8 | RL residual on pure pursuit

Each method gets two panels: the whole path with the robot, and a zoom that
follows the tracked point (the point 0.10 m ahead of the robot), so mm-level
errors are visible. The strip at the bottom shows all four errors over time.

Run:  cd ~/tb3_project/sim && source ../.venv-sim/bin/activate && python make_gifs.py [names...] [--speed 3]
      python make_gifs.py --gazebo        # same, from the ROS node's Gazebo runs in runs/gazebo/
      python make_gifs.py --methods lab8 rl_lab8 rl_lab8_v3 rl_lab8_v4   # any four controllers
Out:  runs/gifs/<trajectory>_4methods.gif  (Gazebo: <trajectory>_4methods_gazebo.gif;
      other --methods: <trajectory>_<m1>+<m2>+<m3>+<m4>[_gazebo].gif)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from tb3sim.rl import P  # noqa: E402
from tb3sim.runners import CONTROLLERS, LABEL, Batch, run  # noqa: E402
from tb3sim.sim import MjxBurger  # noqa: E402
from tb3sim.trajectories import ROOT, SHARED, load  # noqa: E402

METHODS = ["lab8", "pp", "rl_lab8", "rl_pp"]       # default; --methods picks any four
SLOT_COLORS = ["C0", "C2", "C1", "C4"]              # one per panel
OUT = ROOT / "runs" / "gifs"
FPS = 10


def gazebo_poses(name, method, refs, T):
    """Robot poses [T, 3] of a Gazebo run (runs/gazebo/<name>_<method>.csv, written by the ROS node),
    moved into the trajectory file's frame and resampled every 0.05 s."""
    a = np.loadtxt(ROOT / "runs" / "gazebo" / f"{name}_{method}.csv", delimiter=",", skiprows=1)
    a = a[np.concatenate([[True], np.diff(a[:, 0]) > 1e-6])]   # drop repeated time stamps
    t, x, y, th = a[:, 0], a[:, 1], a[:, 2], np.unwrap(a[:, 3])
    # the node placed the path at the robot: its first reference row is the path start
    x0, y0, th0 = a[0, 4], a[0, 5], a[0, 8] - refs[0, 4]
    c, s = np.cos(th0), np.sin(th0)
    xf, yf = c * (x - x0) + s * (y - y0), -s * (x - x0) + c * (y - y0)
    grid = np.arange(T) * P.DT                                   # holds the last pose after the run ends
    return np.stack([np.interp(grid, t, xf), np.interp(grid, t, yf), np.interp(grid, t, th - th0)], 1)


def make(name, poses, refs, L, speed, source="MuJoCo", methods=METHODS):
    COLOR = dict(zip(methods, SLOT_COLORS))
    T = min(len(refs), L + int(1.5 / P.DT))                   # this trajectory + 1.5 s to settle
    refs, poses = refs[:T], {m: p[:T] for m, p in poses.items()}
    pts = {m: poses[m][:, :2] + P.L_POINT * np.stack([np.cos(poses[m][:, 2]), np.sin(poses[m][:, 2])], 1)
           for m in methods}
    err = {m: np.linalg.norm(pts[m] - refs[:, :2], axis=1) for m in methods}
    t = np.arange(T) * P.DT
    lo, hi = refs[:L, :2].min(0) - 0.15, refs[:L, :2].max(0) + 0.15

    fig = plt.figure(figsize=(16, 9.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.55], width_ratios=[1.8, 1, 1.8, 1], hspace=0.3,
                          wspace=0.12, left=0.04, right=0.98, top=0.92, bottom=0.07)
    art = {}
    for i, m in enumerate(methods):
        r, c = divmod(i, 2)
        ax_full, ax_zoom = fig.add_subplot(gs[r, 2 * c]), fig.add_subplot(gs[r, 2 * c + 1])
        for ax in (ax_full, ax_zoom):
            ax.plot(refs[:L, 0], refs[:L, 1], "--", color="0.45", lw=1.0)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
        ax_full.set_xlim(lo[0], hi[0]); ax_full.set_ylim(lo[1], hi[1]); ax_full.grid(alpha=0.25)
        ax_full.set_title(LABEL[m], fontsize=11, color=COLOR[m], fontweight="bold", loc="left")
        trail, = ax_full.plot([], [], color=COLOR[m], lw=1.6)
        body = Circle((0, 0), 0.07, fc=COLOR[m], ec="k", alpha=0.35, lw=0.8)
        ax_full.add_patch(body)
        head, = ax_full.plot([], [], "k-", lw=1.2)
        ztrail, = ax_zoom.plot([], [], color=COLOR[m], lw=2.0)
        zref, = ax_zoom.plot([], [], "o", mfc="none", mec="k", ms=9, mew=1.5)
        zpt, = ax_zoom.plot([], [], "o", color=COLOR[m], ms=6)
        zline, = ax_zoom.plot([], [], "-", color="r", lw=1.0)
        ax_zoom.set_xticks([]); ax_zoom.set_yticks([])
        txt = ax_zoom.text(0.03, 0.96, "", transform=ax_zoom.transAxes, va="top", fontsize=9,
                           bbox=dict(fc="white", ec="0.7", alpha=0.9))
        art[m] = (ax_zoom, trail, body, head, ztrail, zref, zpt, zline, txt)

    ax_e = fig.add_subplot(gs[2, :])
    for m in methods:
        ax_e.plot(t[:L], 100 * err[m][:L], color=COLOR[m], lw=1.1, label=LABEL[m])
    ax_e.set_yscale("log"); ax_e.set_ylim(1e-3, 30); ax_e.set_xlim(0, t[L - 1])
    ax_e.set_ylabel("error (cm)"); ax_e.set_xlabel("time (s)"); ax_e.grid(alpha=0.3, which="both")
    ax_e.legend(fontsize=8, ncol=4, loc="upper left")
    cursor = ax_e.axvline(0, color="k", lw=1)
    fig.suptitle(f"{name}: point 0.10 m ahead of the robot vs the reference ({source})    "
                 "dashed = reference, ring = where the point should be now", fontsize=12)

    step = max(1, int(round(speed / (FPS * P.DT))))
    frames = list(range(0, T, step)) + [T - 1] * FPS          # hold the last frame 1 s

    def draw(k):
        kk = min(k, L - 1)
        for m in methods:
            ax_zoom, trail, body, head, ztrail, zref, zpt, zline, txt = art[m]
            x, y, th = poses[m][k]
            trail.set_data(pts[m][:k + 1, 0], pts[m][:k + 1, 1])
            body.center = (x, y)
            head.set_data([x, x + 0.1 * np.cos(th)], [y, y + 0.1 * np.sin(th)])
            a = max(0, k - 40)                                     # last 2 s in the zoom
            ztrail.set_data(pts[m][a:k + 1, 0], pts[m][a:k + 1, 1])
            px, py = pts[m][k]
            rx, ry = refs[k, :2]
            zref.set_data([rx], [ry]); zpt.set_data([px], [py]); zline.set_data([rx, px], [ry, py])
            half = max(0.02, 1.4 * err[m][k])                     # zoom box follows the error size
            ax_zoom.set_xlim(rx - half, rx + half); ax_zoom.set_ylim(ry - half, ry + half)
            rms = 100 * np.sqrt(np.mean(err[m][:kk + 1] ** 2))
            txt.set_text(f"error now {100 * err[m][k]:.2f} cm\nRMS so far {rms:.2f} cm\nzoom {200 * half:.0f} cm wide")
        cursor.set_xdata([t[kk]])
        return []

    OUT.mkdir(parents=True, exist_ok=True)
    tag = "4methods" if list(methods) == METHODS else "+".join(methods)
    out = OUT / f"{name}_{tag}{'' if source == 'MuJoCo' else '_' + source.lower()}.gif"
    FuncAnimation(fig, draw, frames=frames).save(out, writer=PillowWriter(fps=FPS), dpi=72)
    plt.close(fig)
    print(f"{out}  ({len(frames)} frames, {len(frames) / FPS:.0f} s at {speed:g}x)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=list(SHARED))
    ap.add_argument("--speed", type=float, default=3.0, help="playback speed (1 = real time)")
    ap.add_argument("--gazebo", action="store_true", help="animate the Gazebo runs in runs/gazebo/ instead of MuJoCo")
    ap.add_argument("--methods", nargs=4, choices=CONTROLLERS, default=METHODS, metavar="CONTROLLER",
                    help=f"the four controllers to show (default: {' '.join(METHODS)}); one of {', '.join(CONTROLLERS)}")
    a = ap.parse_args()
    methods = a.methods
    batch = Batch([load(n) for n in a.names])
    if a.gazebo:
        for j, n in enumerate(a.names):
            T = min(batch.T, batch.lens[j] + int(1.5 / P.DT))
            poses = {m: gazebo_poses(n, m, batch.refs[j], T) for m in methods}
            make(n, poses, batch.refs[j][:T], batch.lens[j], a.speed, source="Gazebo", methods=methods)
        return
    sim = MjxBurger()
    poses = {m: run(sim, m, batch)[1][0] for m in methods}           # [N, T, 3] each
    for j, n in enumerate(a.names):
        make(n, {m: poses[m][j] for m in methods}, batch.refs[j], batch.lens[j], a.speed, methods=methods)


if __name__ == "__main__":
    main()
