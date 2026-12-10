"""Explainer figures: shared test paths, wheel-speed demands, the robot, the control-law
geometry (Lab 8 point offset, pure pursuit) and the residual-RL band.

    python3 presentation/figures/fig_explain.py          # all figures
    python3 presentation/figures/fig_explain.py trajectories_bare   # only the no-words paths
    python3 presentation/figures/fig_explain.py robot_bare          # only the no-words robot

Writes presentation/out/explain_*.png (2x slide size; the no-words *_panels/ images and the
robot *_bare images are 4x, the robot ones cropped to the drawing), presentation/data/explain_*.csv
(derived tables) and presentation/out/explain_manifest.json (figure list; every number in
it is recomputed on each run). Deterministic: no randomness anywhere. Takes about a minute on
CPU (~20 s of it the optional MuJoCo cross-check of the half star; skipped if JAX is missing).
A full run rewrites every explain_*.png; the ones committed before Dec 10 have an opaque
paper background and come out transparent.
Also writes presentation/data/explain_facts.csv: numbers quoted in notes/explain.md that no
figure draws, recomputed here (cross_checks()).

Data used (read-only): trajectories/*.npz, sim/tb3sim/burger.xml + assets/*.stl,
runs/gazebo/*.csv, runs/real/*.csv (+ their .json summaries), runs/slower_real,
runs/slow_uneven and the early rosbags runs/real_* (facts only), results/difficulty.md,
results/*_training_log.csv, policies/*.npz metadata, the first residual policy
(policies/rl_lab8.npz as committed in 6c32ea0, Nov 24, read with `git show`), and the
controller code in ros2_ws/src/tb3_tracking (imported, never modified). Needs mujoco,
trimesh, contourpy and Pillow (robot drawings) besides numpy/pandas/matplotlib; optional:
jax (MuJoCo cross-check via sim/tb3sim) and rosbags (rosbag facts).
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style as S  # noqa: E402

ROOT = S.ROOT
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "tb3_tracking"))
sys.path.insert(0, str(ROOT / "sim"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch, PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

from tb3_tracking import pure_pursuit as PPC  # noqa: E402
from tb3_tracking import rl_policy as RLP  # noqa: E402
from tb3_tracking.controllers import lab8_point_offset  # noqa: E402
from tb3_tracking.reference import Reference  # noqa: E402
from tb3sim import trajectories as TJ  # noqa: E402  (NumPy only at import)

OUT, DATA = S.OUT, S.DATA
PFX = "explain_"
DT = 0.05
L_PT = S.L_POINT                     # 0.10 m tracked point
HALF_TRACK = TJ.HALF_TRACK           # 0.08 m
WHEEL_R = 0.033
WHEEL_RIM_MAX = TJ.WHEEL_RIM_MAX     # 6.9 rad/s * 0.033 m = 0.2277 m/s (burger.xml ctrlrange)
REAL_WHEEL = 0.19                    # m/s, sim/tune_classical.py:64 (measured on the real robot)
SLOW_WHEEL = TJ.SLOW_WHEEL           # 0.17 m/s, cap of the *_slow paths
GALLERY = ["eight", "sine", "spiral", "star", "star_round"]
MANIFEST: list[dict] = []
FACTS: dict = {}                     # numbers reused in the notes / manifest


# ====================================================================== helpers
def fig_px(w_px, h_px):
    """Figure of exactly w_px x h_px slide px with manual (pixel) layout."""
    return plt.figure(figsize=(w_px / 100, h_px / 100))


def ax_px(fig, x, y, w, h, **kw):
    """Axes at slide-pixel position (x, y from the TOP-left corner), size w x h px."""
    W, H = fig.get_size_inches() * 100
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


def bare(ax):
    ax.set_axis_off()


def speed_cmap():
    return LinearSegmentedColormap.from_list("seqblue", S.SEQ_BLUE[2:])


def colored_line(ax, x, y, c, cmap, norm, lw_px=4.0, z=2):
    pts = np.column_stack([x, y])
    seg = np.stack([pts[:-1], pts[1:]], 1)
    lc = LineCollection(seg, cmap=cmap, norm=norm, linewidths=S.pt(lw_px), capstyle="round", zorder=z)
    lc.set_array(0.5 * (c[:-1] + c[1:]))
    ax.add_collection(lc)
    return lc


def arrow(ax, p0, p1, color=S.TEXT, lw_px=2.5, head_px=14, z=5, style="-|>", shrink=0, **kw):
    a = FancyArrowPatch(p0, p1, arrowstyle=f"{style},head_length={S.pt(head_px) / 10 * 0.9:.3f},"
                        f"head_width={S.pt(head_px) / 10 * 0.55:.3f}",
                        mutation_scale=10, color=color, lw=S.pt(lw_px), zorder=z,
                        shrinkA=shrink, shrinkB=shrink, joinstyle="miter", capstyle="butt", **kw)
    ax.add_patch(a)
    return a


def text(ax, x, y, s, size="note", color=S.TEXT2, ha="left", va="center", weight="normal", z=6, **kw):
    fs = S.FS[size] if isinstance(size, str) else size
    return ax.text(x, y, s, fontsize=S.pt(fs), color=color, ha=ha, va=va, fontweight=weight, zorder=z, **kw)


def note(fig, x_px, y_px, s, size="small", ha="left", va="top", color=S.TEXT2, **kw):
    """Figure-level caveat note at slide-pixel position (from the top-left)."""
    W, H = fig.get_size_inches() * 100
    return fig.text(x_px / W, 1 - y_px / H, s, fontsize=S.pt(S.FS[size] if isinstance(size, str) else size),
                    color=color, ha=ha, va=va, **kw)


def manifest(file, size_px, shows, takeaway, key_numbers, caveats, slide_use):
    MANIFEST.append(dict(file=f"presentation/out/{file}.png", size_px=size_px, shows=shows, takeaway=takeaway,
                         key_numbers=key_numbers, caveats=caveats, slide_use=slide_use))


def traj(name):
    return S.load_traj(name)


def path_length(d):
    return float(np.sum(np.hypot(np.diff(d["x"]), np.diff(d["y"]))))


def wheel_need(name):
    """Left/right wheel speeds [L, 2] that keep the 0.10 m point exactly on the reference
    (zero-error command, tb3sim.trajectories.point_wheel_speed; same as the ROS
    package's pure_pursuit.center_reference)."""
    r = TJ.load(name)
    return TJ.point_wheel_speed(r)


# ====================================================================== 1. trajectories
def trajectory_stats():
    """Per-path facts (also written to data/explain_trajectories.csv)."""
    rows = []
    for name in GALLERY + ["star_full", "sine_slow", "spiral_slow", "star_slow", "star_round_slow"]:
        d = traj(name)
        r = TJ.load(name)
        sp = np.hypot(d["xdot"], d["ydot"])
        w = d["thdot"]
        moving = sp > 0.02                                    # analyze_difficulty.py's definition
        kappa = np.where(moving, np.abs(w) / np.maximum(sp, 1e-6), 0.0)
        need = np.abs(wheel_need(name)).max(1)
        cen = PPC.center_reference(r, L_PT, DT)
        v_c = np.cos(cen[:, 4]) * r[:, 2] + np.sin(cen[:, 4]) * r[:, 3]
        rows.append(dict(
            name=name, rows=len(r), duration_s=round(d["duration"], 2),
            length_m=round(path_length(d), 3),
            size_x_m=round(float(d["x"].max() - d["x"].min()), 3), size_y_m=round(float(d["y"].max() - d["y"].min()), 3),
            mean_speed_mps=round(float(sp.mean()), 4), max_speed_mps=round(float(sp.max()), 4),
            max_turn_rate_radps=round(float(np.abs(w).max()), 3),
            tightest_radius_m=round(float(1 / kappa[moving].max()), 4),
            fastest_wheel_needed_mps=round(float(need.max()), 4),
            pct_time_wheel_over_0p19=round(float(100 * np.mean(need > REAL_WHEEL)), 1),
            pct_time_wheel_over_0p17=round(float(100 * np.mean(need > SLOW_WHEEL + 1e-9)), 1),
            pct_time_center_backs_up=round(float(100 * np.mean(v_c < -1e-6)), 1),
            min_center_speed_mps=round(float(v_c.min()), 4),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / f"{PFX}trajectories.csv", index=False)
    return df.set_index("name")


START_RING_PX = 8.5                  # start-ring radius (marker 17 px across), slide px


def traj_panel(ax, d, ext, cmap, norm, s, hollow=False):
    """One gallery panel: 0.5 m floor grid (anchored at the start), the path coloured by the speed of
    the tracked point, a start ring with a heading arrow, an end square. s = px per metre.
    hollow=True draws nothing inside the start ring (its paper fill would show on a transparent
    background): the grid and the path are clipped there instead."""
    x0, x1, y0, y1 = ext
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    # 0.5 m floor grid, anchored at the start point
    under = []
    for gx in np.arange(math.ceil(x0 / 0.5) * 0.5, x1, 0.5):
        under.append(ax.axvline(gx, color=S.GRID, lw=S.pt(1.5), zorder=0))
    for gy in np.arange(math.ceil(y0 / 0.5) * 0.5, y1, 0.5):
        under.append(ax.axhline(gy, color=S.GRID, lw=S.pt(1.5), zorder=0))
    sp = np.hypot(d["xdot"], d["ydot"])
    under.append(colored_line(ax, d["x"], d["y"], sp, cmap, norm, lw_px=4.5))
    # start: ring + heading arrow (every path starts at the origin heading +x); end: square
    # (the eight ends where it starts: its square is drawn small, inside the start ring)
    closed = math.hypot(d["x"][-1], d["y"][-1]) < 0.02
    ax.scatter([d["x"][-1]], [d["y"][-1]], s=S.pt(7 if closed else 13) ** 2, marker="s", facecolor=S.TEXT,
               edgecolor=S.PAPER, linewidths=S.pt(1 if closed else 2), zorder=9 if closed else 7)
    ax.scatter([0], [0], s=S.pt(2 * START_RING_PX) ** 2, marker="o", facecolor="none" if hollow else S.PAPER,
               edgecolor=S.TEXT, linewidths=S.pt(3), zorder=8)
    arrow(ax, (0.03, 0.0), (0.20, 0.0), color=S.TEXT, lw_px=3, head_px=15, z=8)
    if hollow:
        big = 10 * max(x1 - x0, y1 - y0)
        sq = np.array([[-big, -big], [big, -big], [big, big], [-big, big], [-big, -big]])
        a = np.linspace(0, -2 * np.pi, 129)
        r = START_RING_PX / s
        verts = np.r_[sq, np.c_[r * np.cos(a), r * np.sin(a)]]
        codes = ([MPath.MOVETO] + [MPath.LINETO] * 3 + [MPath.CLOSEPOLY]
                 + [MPath.MOVETO] + [MPath.LINETO] * 127 + [MPath.CLOSEPOLY])
        hole = PathPatch(MPath(verts, codes), transform=ax.transData, facecolor="none", edgecolor="none")
        for art in under:
            art.set_clip_path(hole)


def fig_trajectory_panels(order=("eight", "spiral", "star", "star_round", "sine"), s=220.0, pad=0.09):
    """Each gallery path as its own image with no words, cropped to its panel, at the gallery's scale
    (220 px per metre for all, so sizes compare), transparent, at 4x:
    out/explain_trajectories_panels/<i>_<name>.png, i = position in the gallery (row 1, then the sine)."""
    cmap, norm = speed_cmap(), Normalize(0.0, 0.20)
    for i, n in enumerate(order, 1):
        d = traj(n)
        ext = (d["x"].min() - pad, d["x"].max() + pad, d["y"].min() - pad, d["y"].max() + pad)
        fig = fig_px((ext[1] - ext[0]) * s, (ext[3] - ext[2]) * s)
        traj_panel(fig.add_axes([0, 0, 1, 1]), d, ext, cmap, norm, s, hollow=True)
        S.save(fig, f"{PFX}trajectories_panels/{i}_{n}", dpi=400)


def fig_trajectories(stats, no_words=False):
    """The five test paths at one scale with names, durations, a speed colour bar and a key.
    no_words=True: the same panels in the same places with no words, colour bar or key
    (-> explain_trajectories_bare.png)."""
    W, H = 1664, 720
    fig = fig_px(W, H)
    cmap, norm = speed_cmap(), Normalize(0.0, 0.20)
    pad = 0.09                       # m around each shape
    s = 220.0                        # px per metre, the same for every panel
    title_h = 66                     # px for the two title lines
    gap = 46                         # px between panels
    left = 34
    row1 = ["eight", "spiral", "star", "star_round"]
    D = {n: traj(n) for n in GALLERY}
    ext = {n: (D[n]["x"].min() - pad, D[n]["x"].max() + pad, D[n]["y"].min() - pad, D[n]["y"].max() + pad)
           for n in GALLERY}
    h1 = max((ext[n][3] - ext[n][2]) for n in row1) * s
    gap = min(70.0, (W - left - 16 - sum((ext[n][1] - ext[n][0]) * s for n in row1)) / (len(row1) - 1))
    y_axes1 = 8 + title_h
    x = left
    axes = {}
    for n in row1:
        w_ = (ext[n][1] - ext[n][0]) * s
        h_ = (ext[n][3] - ext[n][2]) * s
        axes[n] = ax_px(fig, x, y_axes1 + (h1 - h_) / 2 if n != "spiral" else y_axes1, w_, h_)
        axes[n]._title_xy = (x, 8)
        x += w_ + gap
    y2 = y_axes1 + h1 + 26
    w_ = (ext["sine"][1] - ext["sine"][0]) * s
    h_ = (ext["sine"][3] - ext["sine"][2]) * s
    axes["sine"] = ax_px(fig, left, y2 + title_h, w_, h_)
    axes["sine"]._title_xy = (left, y2)
    sine_right = left + w_

    def secs(n):
        return f"{stats.loc[n, 'duration_s']:.0f} s"

    sub = {
        "eight": f"{secs('eight')}  ·  {stats.loc['eight', 'length_m']:.1f} m  ·  no slow copy",
        "sine": f"{secs('sine')} (slow {secs('sine_slow')})  ·  {stats.loc['sine', 'length_m']:.1f} m",
        "spiral": f"{secs('spiral')} (slow {secs('spiral_slow')})  ·  {stats.loc['spiral', 'length_m']:.1f} m",
        "star": f"{secs('star')} (slow {secs('star_slow')})  ·  {stats.loc['star', 'length_m']:.1f} m",
        "star_round": f"{secs('star_round')} (slow {secs('star_round_slow')})  ·  "
                      f"{stats.loc['star_round', 'length_m']:.1f} m",
    }
    names = {"eight": "eight", "sine": "sine", "spiral": "spiral", "star": "star (half size)",
             "star_round": "star_round (10 cm round corners)"}
    for n in GALLERY:
        traj_panel(axes[n], D[n], ext[n], cmap, norm, s, hollow=no_words)
        if not no_words:
            tx, ty = axes[n]._title_xy
            note(fig, tx, ty, names[n], size=26, color=S.TEXT, fontweight="semibold")
            note(fig, tx, ty + 34, sub[n], size=22)
    if no_words:                     # the same panels in the same places, no words and no legend block
        S.save(fig, f"{PFX}trajectories_bare")
        return dict(scale_px_per_m=s)
    # ---- legend / scale block to the right of the sine
    lx = sine_right + 76
    ly = y2 + 2
    note(fig, lx, ly, "Speed of the tracked point on the reference (m/s)", size=24, color=S.TEXT)
    cax = ax_px(fig, lx, ly + 40, 470, 16)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([0, 0.05, 0.10, 0.15, 0.20])
    cb.ax.tick_params(labelsize=S.pt(22), length=S.pt(5), color=S.AXIS, labelcolor=S.TEXT2, pad=S.pt(3))
    # marker key + scale bar (0.5 m at the panels' scale)
    kax = ax_px(fig, lx, ly + 100, W - lx - 10, 40)
    bare(kax)
    kax.set_xlim(0, W - lx - 10)
    kax.set_ylim(0, 40)
    kax.scatter([12], [20], s=S.pt(17) ** 2, marker="o", facecolor=S.PAPER, edgecolor=S.TEXT, linewidths=S.pt(3))
    arrow(kax, (26, 20), (66, 20), color=S.TEXT, lw_px=3, head_px=15)
    text(kax, 80, 20, "start, heading +x", size=22)
    kax.scatter([296], [20], s=S.pt(13) ** 2, marker="s", facecolor=S.TEXT, edgecolor=S.PAPER, linewidths=S.pt(2))
    text(kax, 314, 20, "end", size=22)
    bx0, bx1 = 392, 392 + 0.5 * s
    kax.plot([bx0, bx1], [20, 20], color=S.TEXT2, lw=S.pt(3), solid_capstyle="butt")
    for bx in (bx0, bx1):
        kax.plot([bx, bx], [11, 29], color=S.TEXT2, lw=S.pt(3), solid_capstyle="butt")
    text(kax, bx1 + 12, 20, "0.5 m (= grid; one scale for all)", size=22)
    note(fig, lx, ly + 150,
         "Path = where the point 0.10 m ahead of the robot centre must be (a row every 0.05 s).\n"
         "Slow copies: same shapes, slowed so that no wheel needs more than 0.17 m/s.", size=22)
    S.save(fig, f"{PFX}trajectories")
    return dict(scale_px_per_m=s)


# ====================================================================== 2. wheel demands
NORMAL_C, SLOW_C = S.SEQ_BLUE[11], S.SEQ_BLUE[5]       # darker = faster (as in the gallery)
LIMITS = [  # (value, label, linestyle, colour)
    (0.22, "0.22 m/s  Burger speed limit (spec, controller clip)", (0, (1.2, 2.2)), S.TEXT2),
    (REAL_WHEEL, "≈0.19 m/s  real wheels' top speed (measured)", "-", S.TEXT),
    (SLOW_WHEEL, "0.17 m/s  cap of the slow copies", (0, (6, 4)), S.TEXT2),
]


def demand_table():
    rows = []
    for n in GALLERY:
        for ver in ("normal", "slow"):
            name = n if ver == "normal" else f"{n}_slow"
            if not (S.TRAJ_DIR / f"{name}.npz").exists():
                continue
            need = np.abs(wheel_need(name)).max(1)
            rows.append(dict(path=n, version=ver, file=name, duration_s=round((len(need) - 1) * DT, 2),
                             fastest_wheel_mps=round(float(need.max()), 4),
                             pct_over_0p2277=round(float(100 * np.mean(need > WHEEL_RIM_MAX)), 1),
                             pct_over_0p22=round(float(100 * np.mean(need > 0.22)), 1),
                             pct_over_0p20=round(float(100 * np.mean(need > 0.20)), 1),
                             pct_over_0p19=round(float(100 * np.mean(need > REAL_WHEEL)), 1),
                             pct_over_0p17=round(float(100 * np.mean(need > SLOW_WHEEL + 1e-9)), 1)))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / f"{PFX}demands.csv", index=False)
    return df


def draw_limits(ax, xmax, shade=True):
    if shade:
        ax.axhspan(REAL_WHEEL, 0.27, color=S.PAPER2, lw=0, zorder=0)
    for val, _, ls, col in LIMITS:
        ax.axhline(val, color=col, lw=S.pt(2 if val == REAL_WHEEL else 1.8), ls=ls, zorder=1)


def fig_demands(dem):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axs = S.new_fig(1664, 720, 2, 3, sharey=True)
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06, hspace=0.05, wspace=0.02)
    order = ["eight", "sine", "spiral", "star", "star_round"]
    for ax, n in zip(axs.flat[:5], order):
        tmax = 0
        for ver, col, z in (("slow", SLOW_C, 3), ("normal", NORMAL_C, 4)):
            name = n if ver == "normal" else f"{n}_slow"
            if not (S.TRAJ_DIR / f"{name}.npz").exists():
                continue
            need = np.abs(wheel_need(name)).max(1)
            t = np.arange(len(need)) * DT
            ax.plot(t, need, color=col, lw=S.pt(2.5), zorder=z)
            tmax = max(tmax, t[-1])
        draw_limits(ax, tmax)
        ax.set_xlim(0, tmax)
        ax.set_ylim(0.0, 0.27)
        ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
        S.clean_axes(ax, "y")
        r = dem[(dem.path == n) & (dem.version == "normal")].iloc[0]
        ax.set_title(n if n != "star" else "star (half size)", fontsize=S.pt(26))
        ax.text(1.0, 1.0 + 14 / 300, f"> 0.19 m/s for {r.pct_over_0p19:.0f}% of the run",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=S.pt(22), color=S.TEXT2)
        ax.tick_params(axis="both", labelsize=S.pt(22))
    for ax in axs.flat[:5]:
        ax.set_xlabel("time (s)", labelpad=S.pt(2))
    fig.supylabel("fastest wheel speed needed (m/s)", fontsize=S.pt(26), color=S.TEXT2)
    # ---- summary: peak per path, normal vs slow, same y axis
    ax = axs[1, 2]
    draw_limits(ax, 1)
    for i, n in enumerate(order):
        for ver, col in (("normal", NORMAL_C), ("slow", SLOW_C)):
            m = dem[(dem.path == n) & (dem.version == ver)]
            if len(m):
                y = m.fastest_wheel_mps.iloc[0]
                ax.scatter([i], [y], s=S.pt(16) ** 2, color=col, edgecolor=S.PAPER, linewidths=S.pt(2), zorder=5)
                if ver == "normal":       # labels that would sit on the 0.22 line get a band-coloured box
                    ax.text(i, y + 0.011, f"{y:.3f}", ha="center", va="bottom",
                            fontsize=S.pt(22), color=S.TEXT, zorder=6,
                            bbox=dict(boxstyle="square,pad=0.08", fc=S.PAPER2, ec="none") if y < 0.22 else None)
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["eight", "sine", "spiral", "star", "star\nround"], fontsize=S.pt(22))
    ax.set_title("peak per path (m/s)", fontsize=S.pt(26))
    S.clean_axes(ax, "y")
    ax.tick_params(axis="x", length=0)
    h = [Line2D([], [], color=NORMAL_C, lw=S.pt(3)), Line2D([], [], color=SLOW_C, lw=S.pt(3)),
         Patch(facecolor=S.PAPER2, edgecolor="none")]
    h += [Line2D([], [], color=c, lw=S.pt(2 if v == REAL_WHEEL else 1.8), ls=ls) for v, _, ls, c in LIMITS]
    labels = ["normal path", "slow copy (*_slow)", "beyond the real wheels"] + [lab for _, lab, _, _ in LIMITS]
    fig.legend(h, labels, loc="outside upper left", ncols=3, frameon=False, fontsize=S.pt(22), handlelength=2.2,
               columnspacing=1.6, handletextpad=0.6, labelspacing=0.35)
    S.save(fig, f"{PFX}demands")


# ====================================================================== 2b. wheel top speed (evidence)
_RUN_CSV: dict = {}


def run_csvs(folder):
    """All run logs of runs/<folder> (read once)."""
    if folder not in _RUN_CSV:
        _RUN_CSV[folder] = [pd.read_csv(f) for f in sorted((S.RUNS / folder).glob("*.csv"))]
    return _RUN_CSV[folder]


def speed_pairs(folder, lag, k=10):
    """Per run and wheel: commanded wheel speed (v_cmd -+ 0.08 w_cmd, averaged over a 0.5 s
    window shifted `lag` control ticks earlier) and measured wheel speed (from the logged
    odometry pose over the 0.5 s window)."""
    C, M = [], []
    for df in run_csvs(folder):
        t, x, y = df.t.values, df.x.values, df.y.values
        th = np.unwrap(df.theta.values)
        i0 = np.arange(lag, len(df) - k)
        dt = t[i0 + k] - t[i0]
        ok = dt > 0.3
        thm = 0.5 * (th[i0 + k] + th[i0])
        v = ((x[i0 + k] - x[i0]) * np.cos(thm) + (y[i0 + k] - y[i0]) * np.sin(thm)) / dt
        w = (th[i0 + k] - th[i0]) / dt
        cv = np.concatenate([[0.0], np.cumsum(df.v_cmd.values)])
        cw = np.concatenate([[0.0], np.cumsum(df.w_cmd.values)])
        a, b = i0 - lag, i0 + k - lag
        vc, wc = (cv[b] - cv[a]) / k, (cw[b] - cw[a]) / k
        for sg in (-1.0, 1.0):
            C.append((vc + sg * HALF_TRACK * wc)[ok])
            M.append((v + sg * HALF_TRACK * w)[ok])
    return np.concatenate(C), np.concatenate(M)


def best_lag(folder, lags=range(9)):
    """Command-to-odometry lag (control ticks) that best lines up commanded and measured
    wheel speed where the wheels are not saturated (commands 0.04-0.17 m/s): the lag with
    the smallest median |measured - commanded|. Real: 4 ticks (0.20 s; also best by a
    proportional-fit RMSE). Gazebo: 2 ticks (0.10 s; a proportional-fit RMSE prefers 3,
    which moves the top Gazebo bin by only +0.004 m/s)."""
    score = {}
    for lag in lags:
        C, M = speed_pairs(folder, lag)
        m = (C >= 0.04) & (C < 0.17)
        score[lag] = float(np.median(np.abs(M[m] - C[m])))
    return min(score, key=score.get), score


def wheel_bins():
    rows = []
    for folder in ("real", "gazebo"):
        lag, _ = best_lag(folder)
        C, M = speed_pairs(folder, lag)
        n_runs = len(list((S.RUNS / folder).glob("*.csv")))
        for lo in np.round(np.arange(0.06, 0.30, 0.01), 2):
            m = (C >= lo) & (C < lo + 0.01)
            if m.sum() < 50:
                continue
            q = np.percentile(M[m], [10, 25, 50, 75, 90])
            rows.append(dict(source=folder, runs=n_runs, lag_ticks=lag, cmd_lo=lo, cmd_mid=round(lo + 0.005, 3),
                             n=int(m.sum()), p10=q[0], p25=q[1], median=q[2], p75=q[3], p90=q[4]))
    df = pd.DataFrame(rows)
    df.to_csv(DATA / f"{PFX}wheel_speed_bins.csv", index=False, float_format="%.4f")
    return df


def fig_wheel_limit(bins):
    fig, ax = S.new_fig(800, 720)
    lo, hi = 0.06, 0.30
    ax.plot([lo, hi], [lo, hi], color=S.REF, lw=S.pt(2), zorder=1)
    ax.axhline(REAL_WHEEL, color=S.TEXT, lw=S.pt(1.8), ls=(0, (1.2, 2.2)), zorder=1)
    for src, col, face in (("gazebo", S.TEXT2, S.PAPER), ("real", S.TEXT, S.TEXT)):
        b = bins[bins.source == src]
        ax.fill_between(b.cmd_mid, b.p25, b.p75, color=col, alpha=0.13, lw=0, zorder=2)
        ax.plot(b.cmd_mid, b["median"], color=col, lw=S.pt(2.5), zorder=3)
        ax.scatter(b.cmd_mid, b["median"], s=S.pt(11) ** 2, facecolor=face, edgecolor=col,
                   linewidths=S.pt(2.2), zorder=4)
    rb, gb = bins[bins.source == "real"], bins[bins.source == "gazebo"]
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ticks = [0.10, 0.15, 0.20, 0.25, 0.30]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("commanded wheel speed (m/s)")
    ax.set_ylabel("measured wheel speed (m/s)")
    ax.grid(True, axis="both")
    ax.text(0.297, rb["median"].iloc[-1] - 0.012, f"real robot\n({int(rb.runs.iloc[0])} runs)",
            ha="right", va="top", fontsize=S.pt(22), color=S.TEXT)
    ax.text(0.298, 0.2245, f"Gazebo\n({int(gb.runs.iloc[0])} runs)",
            ha="right", va="top", fontsize=S.pt(22), color=S.TEXT2)
    ax.text(0.172, 0.172 + 0.022, "measured = commanded", rotation=45, rotation_mode="anchor",
            ha="left", va="bottom", fontsize=S.pt(22), color=S.TEXT2, transform_rotates_text=True)
    ax.text(0.064, REAL_WHEEL + 0.004, "0.19 m/s", ha="left", va="bottom", fontsize=S.pt(22), color=S.TEXT)
    lag_s = {src: DT * int(bins[bins.source == src].lag_ticks.iloc[0]) for src in ("real", "gazebo")}
    ax.text(0.064, 0.296,
            "Median (dots) and middle 50% (band)\nper 0.01 m/s bin of the command;\n"
            "both wheels, 0.5 s windows of the\nlogged odometry pose; command\n"
            "shifted by the best-fit lag\n"
            f"(real {lag_s['real']:.2f} s, Gazebo {lag_s['gazebo']:.2f} s)",
            ha="left", va="top", fontsize=S.pt(22), color=S.TEXT2, linespacing=1.25)
    S.save(fig, f"{PFX}wheel_limit")


# ====================================================================== robot geometry
XML = ROOT / "sim" / "tb3sim" / "burger.xml"
ROBOT_FILL, ROBOT_EDGE, TIRE_FILL, LDS_FILL = "#CDD0D6", "#7A808C", "#2E3139", "#B3B7C0"
POINT_C = S.ACCENT                    # the tracked point (highlight colour in every explainer)


def robot_geometry():
    """Everything the drawings use, read from burger.xml (MuJoCo for mass / centre of mass,
    the XML for mesh placement) and the STL meshes. Lengths in m, base frame = axle midpoint
    on the ground plane projection: x forward, y left, z up from the floor."""
    import xml.etree.ElementTree as ET
    import mujoco
    import trimesh
    m = mujoco.MjModel.from_xml_path(str(XML))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    b = m.body("base").id
    axle_z = float(d.xpos[b][2])
    com = d.subtree_com[b] - d.xpos[b]
    root = ET.parse(XML).getroot()
    place = {}
    for g in root.iter("geom"):
        if g.get("class") == "visual":
            place[g.get("mesh")] = [float(v) for v in g.get("pos", "0 0 0").split()]
    for body in root.iter("body"):
        if body.get("name") in ("wheel_left", "wheel_right"):
            bp = np.array([float(v) for v in body.get("pos").split()])
            for g in body.iter("geom"):
                if g.get("class") == "visual":
                    place[g.get("mesh")] = list(bp + np.array([float(v) for v in g.get("pos", "0 0 0").split()]))
    meshes = {}
    for name, pos in place.items():
        mm = trimesh.load(ROOT / "sim" / "tb3sim" / "assets" / f"{name}.stl")
        v = mm.vertices * 0.001 + np.array(pos) + np.array([0.0, 0.0, axle_z])      # z from the floor
        meshes[name] = (v, np.asarray(mm.faces))
    wl, cs = m.geom("wheel_left"), m.geom("caster")
    g = dict(
        axle_z=axle_z, wheel_r=float(m.geom_size[wl.id][0]),
        half_track=float(m.body("wheel_left").pos[1]),
        caster_x=float(m.body("caster").pos[0]), caster_r=float(m.geom_size[cs.id][0]),
        caster_z=float(axle_z + m.body("caster").pos[2]),
        mass=float(m.body_subtreemass[b]), com_x=float(com[0]), com_z=float(d.subtree_com[b][2]),
        wheel_max=float(m.actuator_ctrlrange[0][1]), force_max=float(m.actuator_forcerange[0][1]),
        servo_kv=float(m.actuator_gainprm[0][0]), timestep=float(m.opt.timestep),
        imu=[float(v) for v in m.site("imu").pos], lds_pos=place["lds"], meshes=meshes,
    )
    allv = np.vstack([v for v, _ in meshes.values()])
    g["x_front"], g["x_back"] = float(allv[:, 0].max()), float(allv[:, 0].min())
    base_v = meshes["burger_base"][0]
    g["plate_front"], g["plate_back"] = float(base_v[:, 0].max()), float(base_v[:, 0].min())
    g["plate_half_w"] = float(base_v[:, 1].max())
    tire_v = meshes["left_tire"][0]
    g["tire_w"] = float(tire_v[:, 1].max() - tire_v[:, 1].min())
    g["width"] = float(allv[:, 1].max() - allv[:, 1].min())
    g["height"] = float(allv[:, 2].max())
    g["tip_fwd_deg"] = math.degrees(math.atan2(-g["com_x"], g["com_z"]))
    g["tip_back_deg"] = math.degrees(math.atan2(g["com_x"] - g["caster_x"], g["com_z"]))
    return g


def silhouettes(meshes, names, axes=(0, 1), res=0.00025, pad=0.006):
    """Outline(s) of the union of the meshes' projected triangles: rasterized at `res` m
    (PIL) and traced at the half level (contourpy). Returns a list of [n, 2] loops."""
    from contourpy import contour_generator
    from PIL import Image, ImageDraw
    V, F, off = [], [], 0
    for n in names:
        v, f = meshes[n]
        V.append(v[:, axes])
        F.append(f + off)
        off += len(v)
    P, F = np.vstack(V), np.vstack(F)
    lo, hi = P.min(0) - pad, P.max(0) + pad
    W_, H_ = np.ceil((hi - lo) / res).astype(int)
    img = Image.new("L", (int(W_), int(H_)), 0)
    dr = ImageDraw.Draw(img)
    Q = (P - lo) / res
    for tri in F:
        dr.polygon([tuple(Q[i]) for i in tri], fill=255)
    a = np.asarray(img, float) / 255.0
    gx = lo[0] + (np.arange(W_) + 0.5) * res
    gy = lo[1] + (np.arange(H_) + 0.5) * res
    loops = contour_generator(gx, gy, a).lines(0.5)
    return sorted(loops, key=len, reverse=True)


def loops_to_path(loops, min_len=0):
    from matplotlib.path import Path as MPath
    verts, codes = [], []
    for lp in loops:
        if len(lp) < min_len:
            continue
        verts += list(lp) + [lp[0]]
        codes += [MPath.MOVETO] + [MPath.LINETO] * (len(lp) - 1) + [MPath.CLOSEPOLY]
    return MPath(np.array(verts), codes)


_SIL = {}


def top_shapes(g):
    """Top-view outlines in the base frame: plate (with screw holes), lidar, tires."""
    if "top" not in _SIL:
        _SIL["top"] = dict(
            base=silhouettes(g["meshes"], ["burger_base"]),
            lds=silhouettes(g["meshes"], ["lds"]),
            tires=[silhouettes(g["meshes"], [t])[0] for t in ("left_tire", "right_tire")])
    return _SIL["top"]


def draw_robot_top(ax, g, pose=(0.0, 0.0, 0.0), z=3, alpha=1.0, show_lds=True, lw_px=1.5, fill=ROBOT_FILL):
    """Draw the Burger seen from above at pose (x, y, theta) of the axle midpoint."""
    from matplotlib.patches import PathPatch
    from matplotlib.transforms import Affine2D
    sh = top_shapes(g)
    tr = Affine2D().rotate(pose[2]).translate(pose[0], pose[1]) + ax.transData
    base = PathPatch(loops_to_path([sh["base"][0]] + [l for l in sh["base"][1:] if len(l) > 20]),
                     facecolor=fill, edgecolor=ROBOT_EDGE, lw=S.pt(lw_px), zorder=z, alpha=alpha)
    base.set_transform(tr)
    ax.add_patch(base)
    for t in sh["tires"]:
        pt_ = PathPatch(loops_to_path([t]), facecolor=TIRE_FILL, edgecolor=TIRE_FILL, lw=S.pt(1), zorder=z + 0.1,
                        alpha=alpha)
        pt_.set_transform(tr)
        ax.add_patch(pt_)
    if show_lds:
        lp = PathPatch(loops_to_path([sh["lds"][0]]), facecolor=LDS_FILL, edgecolor=ROBOT_EDGE, lw=S.pt(lw_px * 0.8),
                       zorder=z + 0.2, alpha=alpha)
        lp.set_transform(tr)
        ax.add_patch(lp)


def dim_line(ax, p0, p1, label, side=1, off=0.0, txt_off=0.0, ha="center", va="center", z=8, color=S.TEXT2,
             tick=0.006, lw_px=1.8, size=22, rotate=False, text_pos=None):
    """Dimension line between p0 and p1 (data coords) with end ticks and a label."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-12)
    a, b = p0 + side * off * n, p1 + side * off * n
    ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=S.pt(lw_px), zorder=z, solid_capstyle="butt")
    for q in (a, b):
        ax.plot([q[0] - tick * n[0], q[0] + tick * n[0]], [q[1] - tick * n[1], q[1] + tick * n[1]],
                color=color, lw=S.pt(lw_px), zorder=z, solid_capstyle="butt")
    m_ = (a + b) / 2 + side * txt_off * n if text_pos is None else np.asarray(text_pos)
    rot = math.degrees(math.atan2(d[1], d[0])) if rotate else 0
    ax.text(m_[0], m_[1], label, ha=ha, va=va, fontsize=S.pt(size), color=S.TEXT if color == S.TEXT else S.TEXT2,
            rotation=rot, rotation_mode="anchor", zorder=z + 1)


def render3d(ax, g, cell=0.0015, light=(0.35, -0.55, 0.85)):
    """Shaded 3D render of the visual meshes (vertex-clustering decimation, flat shading)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    L = np.asarray(light, float)
    L /= np.linalg.norm(L)
    base_col = {"burger_base": (0.20, 0.21, 0.24), "lds": (0.33, 0.34, 0.37),
                "left_tire": (0.08, 0.08, 0.09), "right_tire": (0.08, 0.08, 0.09)}
    P, C = [], []
    for name, (v, f) in g["meshes"].items():
        q = np.round(v / cell).astype(np.int64)
        _, idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        nv = np.zeros((len(idx), 3))
        cnt = np.zeros(len(idx))
        np.add.at(nv, inv, v)
        np.add.at(cnt, inv, 1)
        nv /= cnt[:, None]
        nf = inv[f]
        ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
        tri = nv[nf[ok]]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nn = np.linalg.norm(nrm, axis=1)
        keep = nn > 1e-14
        tri, nrm = tri[keep], nrm[keep] / nn[keep, None]
        shade = 0.30 + 0.70 * np.abs(nrm @ L)
        col = np.clip(np.array(base_col[name])[None] * (0.55 + 1.45 * shade[:, None]), 0, 1)
        P.append(tri)
        C.append(col)
    P, C = np.vstack(P), np.vstack(C)
    pc = Poly3DCollection(P, facecolors=C, edgecolors=C, linewidths=0.12, zorder=3)
    ax.add_collection3d(pc)
    return len(P)


ROBOT_AX3 = [0.0, 0.03, 0.30, 0.90]       # (a) 3D render: figure fraction of the 1664 x 720 canvas
ROBOT_TOP = (520, 60, 600, 640)           # (b) top view: slide px (x, y from the top-left, w, h)
PT3D_PX, PT3D_RING_PX = 15, 2             # tracked point in the render: marker size, paper ring width (slide px)
PTTOP_PX, PTTOP_RING_PX = 17, 2.5         # tracked point in the top view


def robot_render_panel(ax3, g, words=True, gap=False):
    """(a) Shaded 3D render of the model meshes, with a line on the floor from the axle to the tracked point.
    gap=True: the point has no paper-coloured ring (it would show on a transparent background) and keeps the
    same violet size; trim_line_3d() then stops the line where the ring ended, so the gap is left empty.
    Returns (number of faces, the line)."""
    ax3.set_facecolor(S.PAPER)
    n_faces = render3d(ax3, g)
    line, = ax3.plot([0.0, L_PT], [0, 0], [0.0005, 0.0005], color=S.TEXT, lw=S.pt(2.5), zorder=1)
    if gap:
        ax3.scatter([L_PT], [0], [0.0005], s=S.pt(PT3D_PX - PT3D_RING_PX) ** 2, color=POINT_C, edgecolor="none",
                    zorder=6, depthshade=False)
    else:
        ax3.scatter([L_PT], [0], [0.0005], s=S.pt(PT3D_PX) ** 2, color=POINT_C, edgecolor=S.PAPER,
                    linewidths=S.pt(PT3D_RING_PX), zorder=6, depthshade=False)
    if words:
        ax3.text(L_PT, 0.0, -0.012, "tracked point", ha="center", va="top", fontsize=S.pt(22), color=S.TEXT)
    ax3.set_xlim(-0.11, 0.11)
    ax3.set_ylim(-0.10, 0.10)
    ax3.set_zlim(0.0, 0.20)
    ax3.set_box_aspect((0.22, 0.20, 0.20), zoom=1.12)
    ax3.view_init(elev=20, azim=-50)
    ax3.set_axis_off()
    return n_faces, line


def trim_line_3d(ax3, line, gap_px):
    """Stop a straight 3D line gap_px slide px (measured on screen) short of its end point, with a butt end.
    Draws the figure once for the view's projection; the result is the same at any save dpi.
    Returns the gap left on screen, slide px."""
    from mpl_toolkits.mplot3d import proj3d
    fig = ax3.figure
    fig.canvas.draw()
    p0, p1 = np.array(line.get_data_3d(), float).T[[0, -1]]

    def screen(p):
        x, y, _ = proj3d.proj_transform(p[0], p[1], p[2], ax3.M)
        return ax3.transData.transform((x, y)) * 100 / fig.dpi

    end, lo, hi = screen(p1), 0.0, 1.0
    for _ in range(60):                   # bisection: the screen distance shrinks along the line
        mid = 0.5 * (lo + hi)
        if np.linalg.norm(screen(p0 + mid * (p1 - p0)) - end) > gap_px:
            lo = mid
        else:
            hi = mid
    q = p0 + lo * (p1 - p0)
    line.set_data_3d([p0[0], q[0]], [p0[1], q[1]], [p0[2], q[2]])
    line.set_solid_capstyle("butt")
    return float(np.linalg.norm(screen(q) - end))


def robot_top_panel(ax, g, words=True, dims=("l", "track", "caster"), l_label=None, gap=False):
    """(b) Top view, to scale: plate and tyres, support triangle (dashed), caster, CoM, axle centre, the arrow
    to the tracked point, and the dimension lines named in dims (l: axle to tracked point, track, caster).
    words=False: no labels except l_label on the l dimension (with words, l_label defaults to 'l = 100 mm').
    gap=True: the tracked point has no paper-coloured ring and keeps the same violet size; nothing else
    reaches into the ring here, so the gap it leaves is empty."""
    hw, wr, cx = g["half_track"], g["wheel_r"], g["com_x"]
    ax.set_aspect("equal")
    ax.set_xlim(-0.150, 0.155)
    ax.set_ylim(-0.168, 0.158)
    bare(ax)
    draw_robot_top(ax, g, show_lds=False)
    tri = np.array([[0, hw], [g["caster_x"], 0], [0, -hw], [0, hw]])
    ax.plot(tri[:, 0], tri[:, 1], color=S.TEXT2, lw=S.pt(1.8), ls=(0, (5, 3)), zorder=6)
    ax.add_patch(Circle((g["caster_x"], 0), g["caster_r"], facecolor=S.PAPER, edgecolor=S.TEXT, lw=S.pt(2), zorder=9))
    ax.scatter([cx], [0], s=S.pt(18) ** 2, marker="P", color=S.TEXT, edgecolor=S.PAPER, linewidths=S.pt(1.5), zorder=9)
    if words:
        ax.text(cx, 0.010, "CoM", ha="center", va="bottom", fontsize=S.pt(22), color=S.TEXT, zorder=11)
    ax.scatter([0], [0], s=S.pt(12) ** 2, marker="o", facecolor=S.TEXT, edgecolor=S.PAPER, linewidths=S.pt(2), zorder=9)
    arrow(ax, (0.0, 0.0), (L_PT - 0.009, 0.0), color=S.TEXT, lw_px=2.5, head_px=14, z=9)
    if gap:
        ax.scatter([L_PT], [0], s=S.pt(PTTOP_PX - PTTOP_RING_PX) ** 2, color=POINT_C, edgecolor="none", zorder=10)
    else:
        ax.scatter([L_PT], [0], s=S.pt(PTTOP_PX) ** 2, color=POINT_C, edgecolor=S.PAPER,
                   linewidths=S.pt(PTTOP_RING_PX), zorder=10)
    if words:
        ax.text(-0.006, -0.010, "axle\ncentre", ha="right", va="top", fontsize=S.pt(22), color=S.TEXT2, zorder=11)
        ax.text(L_PT, -0.016, "tracked\npoint", ha="center", va="top", fontsize=S.pt(22), color=S.TEXT, zorder=11)
    if "l" in dims:                       # l dimension (top)
        top_y = 0.118
        dim_line(ax, (0, top_y), (L_PT, top_y), "")
        ax.plot([0, 0], [hw + g["tire_w"] / 2 + 0.004, top_y + 0.006], color=S.AXIS, lw=S.pt(1.2), zorder=5)
        ax.plot([L_PT, L_PT], [0.013, top_y + 0.006], color=S.AXIS, lw=S.pt(1.2), zorder=5)
        lab = l_label if l_label is not None else (rf"$l$ = {1000 * L_PT:.0f} mm" if words else "")
        if lab:
            ax.text(L_PT / 2, top_y + 0.010, lab, ha="center", va="bottom", fontsize=S.pt(22), color=S.TEXT)
    if "track" in dims:                   # track dimension (left)
        tx = -0.120
        dim_line(ax, (tx, -hw), (tx, hw), "")
        for yy in (hw, -hw):
            ax.plot([-wr - 0.004, tx - 0.006], [yy, yy], color=S.AXIS, lw=S.pt(1.2), zorder=2)
        if words:
            ax.text(tx - 0.006, 0, f"track {1000 * 2 * hw:.0f} mm", rotation=90, ha="right", va="center",
                    fontsize=S.pt(22), color=S.TEXT2)
    if "caster" in dims:                  # caster dimension (bottom)
        bot_y = -0.122
        dim_line(ax, (g["caster_x"], bot_y), (0, bot_y), "")
        ax.plot([g["caster_x"]] * 2, [-g["caster_r"] - 0.003, bot_y - 0.006], color=S.AXIS, lw=S.pt(1.2), zorder=5)
        ax.plot([0, 0], [-hw - g["tire_w"] / 2 - 0.004, bot_y - 0.006], color=S.AXIS, lw=S.pt(1.2), zorder=5)
        if words:
            ax.text(g["caster_x"] / 2, bot_y - 0.010, f"caster {1000 * -g['caster_x']:.0f} mm behind",
                    ha="center", va="top", fontsize=S.pt(22), color=S.TEXT2)


def fig_robot_bare(g, crop_px=8):
    """The render and the top view of explain_robot.png (no side view), in the same places at the same scale,
    with no words: the one label is the distance from the axle to the tracked point, written '10 cm'.
    Transparent, cropped to the drawing plus crop_px slide px, at 4x:
      explain_robot_bare.png            every line of both panels; the track and caster dimension lines
                                        stay, without their numbers
      explain_robot_bare_10cm_only.png  the same with the 10 cm dimension line only
      explain_robot_bare_panels/        each panel alone, same scale: 1_render, 2_top, 2_top_10cm_only
    The tracked point's paper-coloured ring is an empty gap here (gap=True in both panel functions)."""
    label = f"{100 * L_PT:.0f} cm"
    for dims, sfx in ((("l", "track", "caster"), ""), (("l",), "_10cm_only")):
        fig = fig_px(1664, 720)
        ax3 = fig.add_axes(ROBOT_AX3, projection="3d", computed_zorder=False)
        _, line = robot_render_panel(ax3, g, words=False, gap=True)
        ax = ax_px(fig, *ROBOT_TOP)
        robot_top_panel(ax, g, words=False, dims=dims, l_label=label, gap=True)
        ring_out = (PT3D_PX + PT3D_RING_PX) / 2          # where the paper ring ended: 8.5 slide px
        assert abs(trim_line_3d(ax3, line, ring_out) - ring_out) < 0.01
        S.save(fig, f"{PFX}robot_bare{sfx}", dpi=400, crop=crop_px, close=False)
        if not sfx:                       # the render is the same in both versions: saved once
            ax.set_visible(False)
            S.save(fig, f"{PFX}robot_bare_panels/1_render", dpi=400, crop=crop_px, close=False)
            ax.set_visible(True)
        ax3.set_visible(False)
        S.save(fig, f"{PFX}robot_bare_panels/2_top{sfx}", dpi=400, crop=crop_px)


def fig_robot(g):
    from matplotlib.patches import PathPatch
    W, H = 1664, 720
    fig = fig_px(W, H)
    wr, cx, cz = g["wheel_r"], g["com_x"], g["com_z"]
    # ---------------- (a) 3D render of the model meshes
    ax3 = fig.add_axes(ROBOT_AX3, projection="3d", computed_zorder=False)
    n_faces, _ = robot_render_panel(ax3, g)
    note(fig, 26, 12, "TurtleBot3 Burger", size=26, color=S.TEXT, fontweight="semibold")
    note(fig, 26, 46, f"MuJoCo model: {g['mass']:.2f} kg, {1000 * (g['x_front'] - g['x_back']):.0f} × "
         f"{1000 * g['width']:.0f} × {1000 * g['height']:.0f} mm", size=22)
    # ---------------- (b) top view, to scale
    robot_top_panel(ax_px(fig, *ROBOT_TOP), g)
    note(fig, 520, 12, "Top view", size=26, color=S.TEXT, fontweight="semibold")
    note(fig, 520, 46, "dashed: support triangle (wheels + rear caster)", size=22)
    # ---------------- (c) side view, to scale
    axs = ax_px(fig, 1140, 60, 510, 640)
    axs.set_aspect("equal")
    axs.set_xlim(-0.150, 0.135)
    axs.set_ylim(-0.040, 0.305)
    bare(axs)
    if "side" not in _SIL:
        _SIL["side"] = silhouettes(g["meshes"], list(g["meshes"]), axes=(0, 2))
    side = _SIL["side"]
    holes = [l for l in side[1:] if len(l) > 150]
    axs.add_patch(PathPatch(loops_to_path([side[0]] + holes), facecolor=ROBOT_FILL, edgecolor=ROBOT_EDGE,
                            lw=S.pt(1.2), zorder=3))
    axs.add_patch(Circle((0, g["axle_z"]), wr, facecolor=TIRE_FILL, edgecolor=TIRE_FILL, zorder=4))
    axs.add_patch(Circle((0, g["axle_z"]), 0.012, facecolor="#5A5E68", edgecolor="none", zorder=4.1))
    axs.add_patch(Circle((g["caster_x"], g["caster_z"]), g["caster_r"], facecolor=S.PAPER, edgecolor=S.TEXT,
                         lw=S.pt(2), zorder=4.2))
    axs.axhline(0, color=S.AXIS, lw=S.pt(2), zorder=2)
    axs.scatter([cx], [cz], s=S.pt(18) ** 2, marker="P", color=S.TEXT, edgecolor=S.PAPER, linewidths=S.pt(1.5),
                zorder=9)
    axs.text(cx - 0.008, cz + 0.004, "CoM", ha="right", va="bottom", fontsize=S.pt(22), color=S.TEXT, zorder=11,
             bbox=dict(boxstyle="square,pad=0.15", fc=S.PAPER, ec="none"))
    axs.plot([0, cx], [0, cz], color=S.TEXT, lw=S.pt(2.2), zorder=8)
    axs.plot([0, 0], [0, 0.125], color=S.TEXT, lw=S.pt(1.5), ls=(0, (4, 3)), zorder=8)
    ang = g["tip_fwd_deg"]
    r_arc = 0.078
    axs.add_patch(Arc((0, 0), 2 * r_arc, 2 * r_arc, theta1=90, theta2=90 + ang, color=S.TEXT, lw=S.pt(2.2), zorder=8))
    axs.text(0.006, 0.082, f"{ang:.1f}°", ha="left", va="center", fontsize=S.pt(22), color=S.TEXT, zorder=11,
             bbox=dict(boxstyle="square,pad=0.15", fc=S.PAPER, ec="none"))
    hx = 0.058
    dim_line(axs, (hx, 0), (hx, cz), "")
    axs.plot([cx + 0.007, hx + 0.006], [cz, cz], color=S.AXIS, lw=S.pt(1.2), zorder=2)
    axs.text(hx + 0.009, cz / 2, f"{1000 * cz:.1f} mm", ha="left", va="center", fontsize=S.pt(22), color=S.TEXT2)
    dim_line(axs, (-0.128, 0), (-0.128, g["height"]), "")
    axs.plot([-0.134, -0.040], [g["height"], g["height"]], color=S.AXIS, lw=S.pt(1.2), zorder=2)
    axs.text(-0.128, g["height"] + 0.008, f"{1000 * g['height']:.0f} mm", ha="center", va="bottom",
             fontsize=S.pt(22), color=S.TEXT2)
    dim_line(axs, (cx, -0.018), (0, -0.018), "", tick=0.005)
    axs.plot([cx, cx], [cz - 0.008, -0.024], color=S.AXIS, lw=S.pt(1.2), zorder=2.5)
    axs.text(cx / 2, -0.026, f"{1000 * -cx:.1f} mm", ha="center", va="top", fontsize=S.pt(22), color=S.TEXT2)
    note(fig, 1140, 12, "Side view", size=26, color=S.TEXT, fontweight="semibold")
    note(fig, 1140, 46, f"no front caster: tips forward past {ang:.1f}° (model)", size=22)
    S.save(fig, f"{PFX}robot")
    return n_faces


# ====================================================================== 3. Lab 8 point-offset geometry
def fig_offset_geometry(g):
    """Sketch of the Lab 8 law at one instant. Robot outline to scale; the pose, the error
    and the arrow lengths are chosen for legibility (velocity arrows = 1 s of motion), but
    every arrow is computed with the implemented law (controllers.lab8_point_offset)."""
    W, H = 800, 720
    fig = fig_px(W, H)
    ax = ax_px(fig, 10, 70, 780, 470)
    ax.set_aspect("equal")
    bare(ax)
    th = math.radians(35.0)
    hvec, nvec = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
    c = np.zeros(2)
    p = c + L_PT * hvec
    e = np.array([0.050, -0.055])
    pd = p + e
    psi = math.radians(5.0)
    pd_dot = 0.16 * np.array([math.cos(psi), math.sin(psi)])
    k = 1.0
    ref_row = np.array([pd[0], pd[1], pd_dot[0], pd_dot[1], psi, 0.0])
    v, w = lab8_point_offset((c[0], c[1], th), ref_row, k, k, L_PT, w_max=2.0)
    u = pd_dot + k * e
    assert abs(v - u @ hvec) < 1e-12 and abs(w - (u @ nvec) / L_PT) < 1e-12        # law == drawing
    FACTS["offset_sketch"] = dict(v=float(v), w=float(w))
    # reference path: circle through p_d, tangent heading psi, radius 0.6 m (turning left)
    Rp = 0.6
    C0 = pd + Rp * np.array([-math.sin(psi), math.cos(psi)])
    ps = np.radians(np.linspace(-22, 32, 200))
    path = C0[None] + Rp * np.column_stack([np.sin(ps), -np.cos(ps)])
    ax.plot(path[:, 0], path[:, 1], color=S.REF, lw=S.pt(5), solid_capstyle="round", zorder=1)
    draw_robot_top(ax, g, pose=(c[0], c[1], th), z=2, fill="#DADCE1", show_lds=False)
    ax.plot([c[0], p[0]], [c[1], p[1]], color=S.TEXT, lw=S.pt(2), zorder=6)
    ax.scatter([c[0]], [c[1]], s=S.pt(11) ** 2, color=S.TEXT, edgecolor=S.PAPER, linewidths=S.pt(1.5), zorder=9)
    BLUE = S.controller_meta("lab8")["color"]
    # vector diagram (velocities drawn as 1 s of motion)
    arrow(ax, pd, pd + pd_dot, color=S.TEXT2, lw_px=3, head_px=16, z=7, shrink=S.pt(9))
    arrow(ax, p, pd, color=S.TEXT2, lw_px=2.2, head_px=13, z=7, linestyle=(0, (4, 2.5)), shrink=S.pt(9))
    vh, lwn = v * hvec, L_PT * w * nvec
    arrow(ax, p, p + vh, color=BLUE, lw_px=2.2, head_px=13, z=8, linestyle=(0, (4, 2.5)))
    arrow(ax, p + vh, p + vh + lwn, color=BLUE, lw_px=2.2, head_px=13, z=8, linestyle=(0, (4, 2.5)))
    arrow(ax, p, p + u, color=BLUE, lw_px=4, head_px=19, z=9, shrink=S.pt(9))
    ax.scatter([pd[0]], [pd[1]], s=S.pt(15) ** 2, facecolor=S.PAPER, edgecolor=S.TEXT, linewidths=S.pt(2.5), zorder=10)
    ax.scatter([p[0]], [p[1]], s=S.pt(16) ** 2, color=POINT_C, edgecolor=S.PAPER, linewidths=S.pt(2.5), zorder=11)
    aim = pd + pd_dot / k                                  # = p + u: where u points
    ax.scatter([aim[0]], [aim[1]], s=S.pt(13) ** 2, facecolor=S.PAPER, edgecolor=S.TEXT, linewidths=S.pt(2), zorder=10)
    fs = S.pt(24)
    t_ = dict(fontsize=fs, zorder=12)
    ax.text(p[0] - 0.010, p[1] + 0.008, "p", ha="right", va="bottom", color=S.TEXT, fontweight="semibold", **t_)
    ax.text(pd[0] + 0.002, pd[1] - 0.014, r"$p_d(t)$", ha="center", va="top", color=S.TEXT, **t_)
    ax.text(pd[0] + pd_dot[0] * 0.45, pd[1] + pd_dot[1] * 0.45 - 0.012, r"$\dot p_d$  (feed-forward)", ha="left",
            va="top", color=S.TEXT2, **t_)
    ax.text(p[0] + 0.5 * e[0] - 0.008, p[1] + 0.5 * e[1] - 0.006, r"$e$", ha="right", va="center", color=S.TEXT2,
            **t_)
    m_u = p + 0.55 * u
    ax.text(m_u[0], m_u[1] + 0.013, r"$u$", ha="center", va="bottom", color=S.TEXT, **t_)
    ax.text(aim[0] + 0.010, aim[1], r"$p_d + \dot p_d / k$", ha="left", va="center", color=S.TEXT, **t_)
    m_v = p + 0.62 * vh
    ax.text(m_v[0] - 0.010, m_v[1] + 0.006, r"$v\,h$", ha="right", va="bottom", color=S.TEXT, **t_)
    m_w = p + vh + 0.5 * lwn
    ax.text(m_w[0] + 0.010, m_w[1] + 0.004, r"$l\,\omega\,n$", ha="left", va="bottom", color=S.TEXT, **t_)
    mid = c + 0.5 * (p - c)
    ax.text(mid[0] - 0.006, mid[1] + 0.010, r"$l$", ha="right", va="bottom", color=S.TEXT, **t_)
    ax.text(c[0] - 0.030, c[1] + 0.105, "robot (to scale)", ha="center", va="bottom", color=S.TEXT2,
            fontsize=S.pt(22), zorder=12)
    ax.set_xlim(-0.135, 0.40)
    ax.set_ylim(-0.115, 0.190)
    # equations (implemented law: tb3_tracking/controllers.py, lab8_point_offset)
    eq = [(r"$u = \dot p_d + k\,e$,   $e = p_d - p$,   $k = 1\ \mathrm{s^{-1}}$", 26, S.TEXT),
          (r"$v = h \cdot u$,   $\omega = (n \cdot u)\,/\,l$,   $l = 0.10$ m", 26, S.TEXT),
          (r"$h$: heading, $n$: its left normal (unit vectors)", 22, S.TEXT2),
          (r"then $v$ is clipped to $\pm 0.22$ m/s and $\omega$ to $\pm 2.0$ rad/s", 22, S.TEXT2)]
    y0 = 536
    for line, size, col in eq:
        note(fig, 40, y0, line, size=size, color=col)
        y0 += 46 if size == 26 else 36
    note(fig, 40, 14, "Point-offset control (Lab 8)", size=26, color=S.TEXT, fontweight="semibold")
    note(fig, 40, 48, "Sketch: error exaggerated; arrows show 1 s of motion", size=22)
    S.save(fig, f"{PFX}offset_geometry")


# ====================================================================== 4. pure pursuit
def simulate(ref, ctrl, settle=3.0, wheel_max=6.9):
    """Ideal unicycle (NumPy copy of sim/tb3sim/sim.py Unicycle: wheel speeds clipped to
    +-wheel_max rad/s, midpoint heading integration, dt 0.05 s, no delay) driven by the ROS
    package's own controller functions. Start: tracked point on the first reference row,
    facing +x; the run lasts the reference + `settle` s (reference held at its end).
    Reproduces the 'ideal' column of results/difficulty.md (checked: eight/sine/spiral/
    full star, both controllers, to the printed 0.01 cm)."""
    Lr = len(ref)
    T = Lr + int(round(settle / DT))
    R = np.zeros((T, 6))
    R[:Lr] = ref
    R[Lr:, :2] = ref[-1, :2]
    R[Lr:, 4] = ref[-1, 4]
    C = PPC.center_reference(R, L_PT, DT, np.array(Lr)) if ctrl == "pp" else None
    st = np.array([-L_PT, 0.0, 0.0])
    poses, cmds = np.zeros((T, 3)), np.zeros((T, 2))
    for t in range(T):
        poses[t] = st
        if ctrl == "lab8":
            v, w = lab8_point_offset(tuple(st), R[t], 1.0, 1.0, L_PT, w_max=2.0)
        else:
            v, w = PPC.pure_pursuit(st, C[t], C[min(t + int(round(PPC.TAU / DT)), T - 1)], PPC.KV, w_max=2.0)
        cmds[t] = v, w
        wl, wr = np.clip([(v - w * HALF_TRACK) / WHEEL_R, (v + w * HALF_TRACK) / WHEEL_R], -wheel_max, wheel_max)
        va, wa = WHEEL_R * (wl + wr) / 2, WHEEL_R * (wr - wl) / (2 * HALF_TRACK)
        thm = st[2] + 0.5 * wa * DT
        st = st + DT * np.array([va * math.cos(thm), va * math.sin(thm), wa])
    pt = poses[:, :2] + L_PT * np.column_stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])])
    err = np.hypot(*(pt[:Lr] - R[:Lr, :2]).T)
    return dict(poses=poses, pt=pt, err=err, rms=float(np.sqrt(np.mean(err ** 2))), cmds=cmds, center=C, Lr=Lr)


def mujoco_check(names=("star", "star_round")):
    """The same paths in the repo's MuJoCo model (tb3sim.runners.run with tb3sim.sim.MjxBurger,
    default controllers, one env per path on CPU: about 20 s). RMS / max over the reference
    duration, as simulate(). None when JAX / MuJoCo are not installed."""
    if "mujoco" in FACTS:
        return FACTS["mujoco"]
    try:
        from tb3sim.runners import Batch, run as sim_run
        from tb3sim.sim import MjxBurger
    except ImportError:
        FACTS["mujoco"] = None
        return None
    batch, sim, out = Batch([TJ.load(n) for n in names]), MjxBurger(), {}
    for c in ("lab8", "pp"):
        m, _ = sim_run(sim, c, batch)
        for j, n in enumerate(names):
            out[(c, n)] = dict(rms=float(m["rms_err"][0, j]), max=float(m["max_err"][0, j]))
    FACTS["mujoco"] = out
    return out


def pp_sketch(ax):
    """Pure-pursuit geometry at one instant (sketch, lookahead exaggerated). The arc is the
    one the implemented law steers along: kappa = w / v from PPC.pure_pursuit."""
    Rc, cc = 0.50, np.array([0.0, 0.53])               # centre path: circle, counter-clockwise
    vref = 0.19

    def row(phi):
        h = phi + math.pi / 2
        return np.array([cc[0] + Rc * math.cos(phi), cc[1] + Rc * math.sin(phi), vref * math.cos(h),
                         vref * math.sin(h), h, vref / Rc])
    phi_c = math.atan2(-0.88, 0.48)
    carrot, now = row(phi_c), row(math.radians(-88.0))
    pose = np.array([0.0, 0.0, 0.0])
    v, w = PPC.pure_pursuit(pose, now, carrot, PPC.KV, w_max=2.0)
    xb, yb = carrot[0], carrot[1]
    Ld2 = xb * xb + yb * yb
    kappa = 2 * yb / Ld2
    assert abs(w / v - kappa) < 1e-9
    FACTS["pp_sketch"] = dict(v=float(v), w=float(w), kappa=float(kappa), Ld=float(math.sqrt(Ld2)))
    ph = np.radians(np.linspace(-114, -28, 300))
    ax.plot(cc[0] + Rc * np.cos(ph), cc[1] + Rc * np.sin(ph), color=S.TEXT2, lw=S.pt(2.5), ls=(0, (6, 4)), zorder=1)
    draw_robot_top(ax, _G, pose=tuple(pose), z=2, fill="#DADCE1", show_lds=False)
    ORANGE = S.controller_meta("pp")["color"]
    ax.plot([0, 0.40], [0, 0], color=S.TEXT2, lw=S.pt(1.5), zorder=3)
    Rk = 1 / kappa
    a1 = math.degrees(math.atan2(yb - Rk, xb))
    ax.add_patch(Arc((0, Rk), 2 * Rk, 2 * Rk, theta1=-90, theta2=a1, color=ORANGE, lw=S.pt(4.5), zorder=6))
    ax.plot([0, xb], [0, yb], color=S.TEXT, lw=S.pt(1.8), zorder=5)
    ax.plot([xb, xb], [0, yb], color=S.TEXT, lw=S.pt(1.8), ls=(0, (2, 2)), zorder=5)
    ax.plot([xb - 0.012, xb - 0.012, xb], [0, 0.012, 0.012], color=S.TEXT, lw=S.pt(1.2), zorder=5)
    ax.scatter([0], [0], s=S.pt(11) ** 2, color=S.TEXT, edgecolor=S.PAPER, linewidths=S.pt(1.5), zorder=9)
    ax.scatter([xb], [yb], s=S.pt(18) ** 2, color=ORANGE, edgecolor=S.TEXT, linewidths=S.pt(2), zorder=9)
    ax.scatter([L_PT], [0], s=S.pt(13) ** 2, color=POINT_C, edgecolor=S.PAPER, linewidths=S.pt(2), zorder=9)
    t_ = dict(fontsize=S.pt(24), zorder=12)
    ax.text(xb - 0.016, yb + 0.012, "carrot", ha="right", va="bottom", color=S.TEXT, fontweight="semibold", **t_)
    ax.text(xb + 0.016, yb - 0.006, "centre path\n0.4 s ahead", ha="left", va="top", color=S.TEXT2,
            fontsize=S.pt(22), zorder=12)
    ax.text(0.5 * xb - 0.010, 0.5 * yb + 0.010, r"$L_d$", ha="right", va="bottom", color=S.TEXT, **t_)
    ax.text(xb - 0.007, 0.45 * yb, r"$y_b$", ha="right", va="center", color=S.TEXT, **t_)
    ax.text(0.405, 0.0, r"$x_b$", ha="left", va="center", color=S.TEXT2, **t_)
    ax.text(0.215, -0.012, "steering arc", ha="center", va="top", color=S.TEXT, **t_)
    ax.text(L_PT, -0.012, "p", ha="center", va="top", color=S.TEXT, fontweight="semibold", **t_)
    ax.text(-0.205, 0.105, "centre path\n(computed from\nthe point path)", ha="left", va="bottom", color=S.TEXT2,
            fontsize=S.pt(22), zorder=12)
    ax.set_xlim(-0.215, 0.47)
    ax.set_ylim(-0.115, 0.27)
    ax.set_aspect("equal")
    bare(ax)


_G = None


def fig_pure_pursuit(g):
    global _G
    _G = g
    W, H = 1664, 720
    fig = fig_px(W, H)
    # ---------------- left: geometry sketch
    axl = ax_px(fig, 10, 92, 650, 380)
    pp_sketch(axl)
    note(fig, 36, 12, "Pure pursuit on the centre path", size=26, color=S.TEXT, fontweight="semibold")
    note(fig, 36, 46, "Sketch: lookahead exaggerated (simulated median 6-8 cm)", size=22)
    eq = [(r"$\kappa = 2\,y_b\,/\,L_d^{\,2}$,   $\omega = v\,\kappa$", 26, S.TEXT),
          (r"$v = v_{ref} + k_v\,d$,   $k_v = 4\ \mathrm{s^{-1}}$", 26, S.TEXT),
          (r"$d$: how far the centre reference is ahead of the robot", 22, S.TEXT2),
          (r"$|v| \leq \min(0.22\ \mathrm{m/s},\ 2.0/|\kappa|)$;  $v < 0$ backs up on the same arc", 22, S.TEXT2)]
    y0 = 494
    for line, size, col in eq:
        note(fig, 36, y0, line, size=size, color=col)
        y0 += 50 if size == 26 else 38
    # ---------------- right: half star, simulated
    ref = TJ.load("star")
    sims = {c: simulate(ref, c) for c in ("lab8", "pp")}
    Lr = len(ref)
    C = sims["pp"]["center"][:Lr]
    vc = C[:, 2] * np.cos(C[:, 4]) + C[:, 3] * np.sin(C[:, 4])
    back = vc < 0
    tt = np.arange(Lr) * DT
    df = pd.DataFrame(dict(t=tt, x_ref=ref[:, 0], y_ref=ref[:, 1], x_centre=C[:, 0], y_centre=C[:, 1],
                           v_centre=vc, x_lab8=sims["lab8"]["pt"][:Lr, 0], y_lab8=sims["lab8"]["pt"][:Lr, 1],
                           err_lab8_m=sims["lab8"]["err"], x_pp=sims["pp"]["pt"][:Lr, 0],
                           y_pp=sims["pp"]["pt"][:Lr, 1], err_pp_m=sims["pp"]["err"]))
    df.to_csv(DATA / f"{PFX}pp_star_sim.csv", index=False, float_format="%.5f")
    FACTS["pp_star"] = dict(rms_lab8=sims["lab8"]["rms"], rms_pp=sims["pp"]["rms"],
                            max_lab8=float(sims["lab8"]["err"].max()), max_pp=float(sims["pp"]["err"].max()),
                            back_frac=float(back.mean()), t_max_pp=float(tt[np.argmax(sims["pp"]["err"])]))
    axr = ax_px(fig, 700, 150, 950, 566)
    axr.set_aspect("equal")
    bare(axr)
    ORANGE, BLUE = S.controller_meta("pp")["color"], S.controller_meta("lab8")["color"]
    axr.plot(ref[:, 0], ref[:, 1], color=S.REF, lw=S.pt(7), solid_capstyle="round", solid_joinstyle="round", zorder=1)
    axr.plot(C[:, 0], C[:, 1], color=S.TEXT2, lw=S.pt(2), ls=(0, (5, 3)), zorder=2)
    Cb = np.where(back[:, None], C[:, :2], np.nan)
    axr.plot(Cb[:, 0], Cb[:, 1], color=S.TEXT, lw=S.pt(4), solid_capstyle="butt", zorder=3)
    lab8_pt, pp_pt = sims["lab8"]["pt"][:Lr], sims["pp"]["pt"][:Lr]
    axr.plot(lab8_pt[:, 0], lab8_pt[:, 1], color=BLUE, lw=S.pt(3), zorder=4)
    axr.plot(pp_pt[:, 0], pp_pt[:, 1], color=ORANGE, lw=S.pt(3), zorder=5)
    i = int(np.argmax(sims["pp"]["err"]))
    a_, b_ = ref[i, :2], pp_pt[i]
    axr.plot([a_[0], b_[0]], [a_[1], b_[1]], color=S.TEXT, lw=S.pt(2), zorder=7)
    axr.scatter([a_[0], b_[0]], [a_[1], b_[1]], s=S.pt(9) ** 2, color=S.TEXT, zorder=7)
    axr.text(b_[0] + 0.03, b_[1] - 0.01, f"{100 * sims['pp']['err'][i]:.1f} cm at t = {tt[i]:.1f} s",
             ha="left", va="top", fontsize=S.pt(22), color=S.TEXT, zorder=8)
    axr.scatter([ref[0, 0]], [ref[0, 1]], s=S.pt(16) ** 2, facecolor=S.PAPER, edgecolor=S.TEXT,
                linewidths=S.pt(2.5), zorder=8)
    axr.text(ref[0, 0], ref[0, 1] - 0.035, "start", ha="center", va="top", fontsize=S.pt(22), color=S.TEXT2)
    sb_x, sb_y = 1.05, -0.95
    axr.plot([sb_x, sb_x + 0.2], [sb_y, sb_y], color=S.TEXT, lw=S.pt(3), solid_capstyle="butt")
    axr.text(sb_x + 0.1, sb_y + 0.015, "0.2 m", ha="center", va="bottom", fontsize=S.pt(22), color=S.TEXT2)
    axr.set_xlim(-0.16, 1.62)
    axr.set_ylim(-0.99, 0.07)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=S.REF, lw=S.pt(7)),
          Line2D([], [], color=S.TEXT2, lw=S.pt(2), ls=(0, (5, 3))),
          Line2D([], [], color=S.TEXT, lw=S.pt(4)),
          Line2D([], [], color=BLUE, lw=S.pt(3)),
          Line2D([], [], color=ORANGE, lw=S.pt(3))]
    ls_ = ["point reference", "centre reference", f"centre backs up ({100 * back.mean():.0f}% of the time)",
           f"Lab 8: RMS {100 * sims['lab8']['rms']:.2f} cm, max {100 * sims['lab8']['err'].max():.1f} cm",
           f"pure pursuit: RMS {100 * sims['pp']['rms']:.2f} cm, max {100 * sims['pp']['err'].max():.1f} cm"]
    kw = dict(fontsize=S.pt(22), frameon=False, handlelength=1.8, borderaxespad=0.0, labelcolor=S.TEXT,
              columnspacing=1.4, handletextpad=0.6, loc="upper left")
    fig.legend(hs[:3], ls_[:3], ncols=3, bbox_to_anchor=(700 / W, 1 - 84 / H), **kw)
    fig.legend(hs[3:], ls_[3:], ncols=2, bbox_to_anchor=(700 / W, 1 - 118 / H), **kw)
    note(fig, 700, 12, "Half star, tracked point (simulated)", size=26, color=S.TEXT, fontweight="semibold")
    note(fig, 700, 46, "Ideal unicycle: no delay, wheels capped at 6.9 rad/s (0.228 m/s); controllers = node code",
         size=22)
    mj = mujoco_check()
    if mj:          # physics cross-check: the gap survives, Lab 8's own error grows (0.43 -> 0.73 cm)
        note(fig, 1372, 500, "Same path in MuJoCo\n(repo's Burger model):\n"
             f"Lab 8 RMS {100 * mj[('lab8', 'star')]['rms']:.2f} cm,\n"
             f"pure pursuit {100 * mj[('pp', 'star')]['rms']:.2f} cm", size=22, linespacing=1.25)
    S.save(fig, f"{PFX}pure_pursuit")
    return sims


# ====================================================================== 6. residual band (policy v1)
V1_COMMIT = "6c32ea0"       # policies/rl_lab8.npz as committed on Nov 24 (the file the Nov 24 runs used)
RESID_RUN = "real/sine_rl_lab8_20261124-142446"      # real robot, first residual policy
RESID_SAME_DAY = ["real/sine_rl_lab8_20261124-142319"]
RESID_LAB8 = "real/sine_lab8_20261124-141426"        # Lab 8 alone, same path, same session


def band_edges(base, dv, dw):
    return (np.clip(base[:, 0] - dv, -RLP.V_MAX, RLP.V_MAX), np.clip(base[:, 0] + dv, -RLP.V_MAX, RLP.V_MAX),
            np.clip(base[:, 1] - dw, -RLP.W_MAX, RLP.W_MAX), np.clip(base[:, 1] + dw, -RLP.W_MAX, RLP.W_MAX))


def residual_reconstruction(run=RESID_RUN, same_day=tuple(RESID_SAME_DAY), lab8=RESID_LAB8):
    """Lab 8 base command recomputed from the logged pose and reference
    (controllers.lab8_point_offset, k = 1, l = 0.10, w_max = 2), the allowed band
    clip(base +- (dv, dw)) and the logged final command. Check: the v1 policy (git show
    6c32ea0:policies/rl_lab8.npz) re-run on the logged inputs (reference rebuilt from the
    trajectory file and the logged start pose; previous command taken from the log)."""
    f = S.RUNS / f"{run}.csv"
    df = pd.read_csv(f)
    js = json.loads(f.with_suffix(".json").read_text())
    blob = subprocess.run(["git", "-C", str(ROOT), "show", f"{V1_COMMIT}:policies/rl_lab8.npz"],
                          capture_output=True, check=True).stdout
    with tempfile.TemporaryDirectory() as td:
        pth = Path(td) / "rl_lab8_v1.npz"
        pth.write_bytes(blob)
        P = RLP.Policy(str(pth))
    ref = Reference(str(ROOT / "trajectories" / f"{js['trajectory']}.npz"))
    x0, y0, th0 = df.x[0], df.y[0], df.theta[0]
    ref.set_origin((x0 + L_PT * math.cos(th0), y0 + L_PT * math.sin(th0), th0))
    base, rerun, raw, ref_err = [], [], [], 0.0
    for i, r in enumerate(df.itertuples()):
        pose = (r.x, r.y, r.theta)
        row = (r.x_d, r.y_d, r.xdot_d, r.ydot_d, r.theta_d, r.thetadot_d)
        ref_err = max(ref_err, float(np.abs(np.array(row) - ref.sample(r.t)[0]).max()))
        bc = lab8_point_offset(pose, row, 1.0, 1.0, L_PT, w_max=2.0)
        rows = [ref.sample(r.t + k * DT)[0] for k in RLP.LOOKAHEAD]
        if i > 0:
            P.prev = np.array([df.v_cmd[i - 1] / RLP.V_MAX, df.w_cmd[i - 1] / RLP.W_MAX])
        # the network's own output a (before clip(a, -1, 1)): |a| >= 1 = the policy asks for the band edge
        raw.append(RLP.mlp(P.layers, RLP.observe(np.asarray(pose, float), np.asarray(rows, float), P.prev,
                                                 base_cmd=np.asarray(bc, float))))
        rerun.append(P(pose, rows, bc))
        base.append(bc)
    base, rerun, raw = np.array(base), np.array(rerun), np.array(raw)
    v_lo, v_hi, w_lo, w_hi = band_edges(base, P.dv, P.dw)
    out = pd.DataFrame(dict(t=df.t, v_base=base[:, 0], w_base=base[:, 1], v_lo=v_lo, v_hi=v_hi, w_lo=w_lo, w_hi=w_hi,
                            v_cmd=df.v_cmd, w_cmd=df.w_cmd, v_rerun=rerun[:, 0], w_rerun=rerun[:, 1]))
    out.to_csv(DATA / f"{PFX}residual_{Path(run).name}.csv", index=False, float_format="%.5f")
    tol_v, tol_w = 1e-3, 1e-2                           # "at an edge": within 1 mm/s, 0.01 rad/s
    at_v = (np.abs(out.v_cmd - out.v_lo) < tol_v) | (np.abs(out.v_cmd - out.v_hi) < tol_v)
    at_w = (np.abs(out.w_cmd - out.w_lo) < tol_w) | (np.abs(out.w_cmd - out.w_hi) < tol_w)
    rms_of = lambda r: float(json.loads((S.RUNS / f"{r}.json").read_text())["offset_point_rms_err_cm"])  # noqa: E731
    return out, dict(run=run, traj=js["trajectory"], dv=float(P.dv), dw=float(P.dw), n=len(df),
                     ref_recon_max=ref_err, rerun_v_max=float(np.abs(out.v_rerun - out.v_cmd).max()),
                     rerun_w_max=float(np.abs(out.w_rerun - out.w_cmd).max()),
                     at_edge_v=float(at_v.mean()), at_edge_w=float(at_w.mean()),
                     raw_sat_v=float(np.mean(np.abs(raw[:, 0]) >= 0.999)),
                     raw_sat_w=float(np.mean(np.abs(raw[:, 1]) >= 0.999)),
                     raw_up_v=float(np.mean(raw[:, 0] >= 0.999)),
                     raw_med_v=float(np.median(np.abs(raw[:, 0]))), raw_med_w=float(np.median(np.abs(raw[:, 1]))),
                     v_at_cap=float(np.mean(np.abs(out.v_cmd) > RLP.V_MAX - 1e-4)),
                     base_v_at_cap=float(np.mean(np.abs(out.v_base) > RLP.V_MAX - 1e-4)),
                     rms=rms_of(run), rms_same_day=[rms_of(r) for r in same_day], rms_lab8=rms_of(lab8),
                     jitter=float(np.abs(np.diff(out.w_cmd)).mean()),
                     policy_path=js.get("policy"), duration=float(out.t.max()))


def gazebo_double_tick_check():
    """Gazebo logs: time advances in 0.1 s steps with two control ticks per stamp and the same
    pose in both rows (state updated at 10 Hz). Returns the share of zero time steps."""
    df = pd.read_csv(S.RUNS / "gazebo" / "eight_rl_lab8.csv")
    d = np.diff(df.t.values)
    return dict(zero_dt=float(np.mean(d < 1e-9)), same_pose=float(np.mean((np.diff(df.x) == 0) & (np.diff(df.y) == 0))))


def fig_residual(out, fx):
    AQUA = S.controller_meta("rl_lab8", None)["color"]
    BLUE = S.controller_meta("lab8")["color"]
    W, H = 1664, 600
    fig = fig_px(W, H)
    axv = ax_px(fig, 118, 70, 1130, 205)
    axw = ax_px(fig, 118, 300, 1130, 205, sharex=axv)
    for ax, q, lab, lim, ticks in ((axv, "v", "v (m/s)", (-0.01, 0.245), [0, 0.1, 0.2]),
                                   (axw, "w", "ω (rad/s)", (-2.25, 2.25), [-2, -1, 0, 1, 2])):
        ax.fill_between(out.t, out[f"{q}_lo"], out[f"{q}_hi"], color=AQUA, alpha=0.22, lw=0, zorder=1)
        ax.plot(out.t, out[f"{q}_base"], color=BLUE, lw=S.pt(3.5), zorder=3)
        ax.plot(out.t, out[f"{q}_cmd"], color=AQUA, lw=S.pt(2.4), zorder=4)
        ax.set_ylabel(lab)
        ax.set_ylim(*lim)
        ax.set_yticks(ticks)
        ax.grid(True, axis="y")
        ax.grid(False, axis="x")
    axw.axhline(0, color=S.AXIS, lw=S.pt(1.5), zorder=0)
    axv.tick_params(labelbottom=False)
    axw.set_xlabel("time (s)")
    axw.set_xlim(0, out.t.max())
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=BLUE, lw=S.pt(3.5)),
          Patch(facecolor=AQUA, alpha=0.22, edgecolor="none"),
          Line2D([], [], color=AQUA, lw=S.pt(2.4))]
    ls_ = ["Lab 8 command (recomputed from the log)",
           f"allowed: Lab 8 ± {fx['dv']:.2f} m/s, ± {fx['dw']:.1f} rad/s",
           "final command sent (logged)"]
    fig.legend(hs, ls_, loc="upper left", bbox_to_anchor=(20 / W, 1 - 6 / H), ncols=3, frameon=False,
               fontsize=S.pt(24), handlelength=1.8, columnspacing=1.6, labelcolor=S.TEXT)
    x0 = 1290
    note(fig, x0, 74, "Real robot, sine path", size=24, color=S.TEXT, fontweight="semibold")
    note(fig, x0, 106, "Nov 24, first residual policy", size=22)
    note(fig, x0, 160, "Final command at a band edge", size=22, color=S.TEXT)
    note(fig, x0, 190, f"v: {100 * fx['at_edge_v']:.0f}% of steps", size=22, color=S.TEXT)
    note(fig, x0, 220, f"ω: {100 * fx['at_edge_w']:.0f}% of steps", size=22, color=S.TEXT)
    note(fig, x0, 274, "Tracking RMS", size=22, color=S.TEXT)
    others = ", ".join(f"{r:.2f}" for r in fx["rms_same_day"])
    note(fig, x0, 304, f"this run {fx['rms']:.2f} cm", size=22, color=S.TEXT)
    note(fig, x0, 334, f"other run that day {others} cm", size=22, color=S.TEXT)
    note(fig, x0, 364, f"Lab 8 alone {fx['rms_lab8']:.2f} cm", size=22, color=S.TEXT)
    note(fig, x0, 418, "Check: the policy re-run on", size=22)
    note(fig, x0, 448, "the logged inputs matches the", size=22)
    note(fig, x0, 478, f"log to {fx['rerun_v_max']:.4f} m/s, {fx['rerun_w_max']:.3f} rad/s", size=22)
    S.save(fig, f"{PFX}residual_idea")


# ====================================================================== cross-checks (facts table)
FACT_ROWS: list[dict] = []


def fact(name, value, unit, source):
    FACT_ROWS.append(dict(fact=name, value=value, unit=unit, source=source))


def difficulty_ideal_table():
    """results/difficulty.md, section 'ideal': {controller label: {path: cm}}."""
    lines = (ROOT / "results" / "difficulty.md").read_text().splitlines()
    i = lines.index("**ideal**")
    hdr = [c.strip() for c in lines[i + 2].strip("|").split("|")]
    out = {}
    for ln in lines[i + 4:]:
        if not ln.startswith("|"):
            break
        cells = [c.strip() for c in ln.strip("|").split("|")]
        out[cells[0]] = dict(zip(hdr[1:], map(float, cells[1:])))
    return out


def cross_checks():
    """Numbers quoted in notes/explain.md that no figure draws, recomputed here."""
    # 1. the NumPy ideal unicycle reproduces results/difficulty.md 'ideal' (old full-size star)
    tab = difficulty_ideal_table()
    worst = 0.0
    for ctrl, label in (("lab8", "Lab 8"), ("pp", "pure pursuit")):
        for col, name in (("eight", "eight"), ("star", "star_full"), ("sine", "sine"), ("spiral", "spiral")):
            r = 100 * simulate(TJ.load(name), ctrl)["rms"]
            worst = max(worst, abs(round(r, 2) - tab[label][col]))
            fact(f"ideal RMS {ctrl} {name}", round(r, 3), "cm", f"simulate(); results/difficulty.md ideal = {tab[label][col]}")
    fact("max |simulate() - difficulty.md ideal| (rounded to 0.01)", round(worst, 3), "cm", "results/difficulty.md")
    # 2. star_round in the same simulation, and pure pursuit's lookahead distance L_d
    for name in GALLERY:
        ref = TJ.load(name)
        for ctrl in ("lab8", "pp"):
            s = simulate(ref, ctrl)
            if not any(r["fact"] == f"ideal RMS {ctrl} {name}" for r in FACT_ROWS):
                fact(f"ideal RMS {ctrl} {name}", round(100 * s["rms"], 3), "cm", "simulate()")
            fact(f"ideal max err {ctrl} {name}", round(100 * float(s["err"].max()), 2), "cm", "simulate()")
            if ctrl == "pp":
                C, Pz, T = s["center"], s["poses"], len(s["center"])
                car = C[np.minimum(np.arange(T) + int(round(PPC.TAU / DT)), T - 1)]
                Ld = np.hypot(car[:, 0] - Pz[:, 0], car[:, 1] - Pz[:, 1])[: s["Lr"]]
                fact(f"pp lookahead L_d median {name}", round(100 * float(np.median(Ld)), 1), "cm", "simulate()")
                fact(f"pp lookahead L_d p90 {name}", round(100 * float(np.percentile(Ld, 90)), 1), "cm", "simulate()")
    mj = mujoco_check()
    if mj:
        for (c, n), r in mj.items():
            src = "tb3sim.runners.run(MjxBurger(), ...), 1 env per path, CPU"
            fact(f"MuJoCo RMS {c} {n}", round(100 * r["rms"], 3), "cm", src)
            fact(f"MuJoCo max err {c} {n}", round(100 * r["max"], 2), "cm", src)
    # 3. the v1 policy was still the one in use on Dec 6 (spiral run re-run to the log)
    _, sp = residual_reconstruction("real/spiral_rl_lab8_20261206-143149", same_day=(),
                                    lab8="real/spiral_lab8_20261206-142459")
    for k in ("at_edge_v", "at_edge_w", "raw_sat_w", "rms", "rms_lab8", "rerun_v_max", "rerun_w_max"):
        fact(f"real spiral Dec 6 rl_lab8 (v1): {k}", float(f"{sp[k]:.5g}"), "", "runs/real/spiral_rl_lab8_20261206-143149")
    # 4. slow-path sessions (not in the wheel-limit figure): measured wheel speed at high commands
    lag = int(FACTS["bins"][FACTS["bins"].source == "real"].lag_ticks.iloc[0])
    for folder in ("slower_real", "slow_uneven"):
        C, M = speed_pairs(folder, lag)
        med = [float(np.median(M[(C >= lo) & (C < lo + 0.01)])) for lo in np.round(np.arange(0.20, 0.30, 0.01), 2)
               if ((C >= lo) & (C < lo + 0.01)).sum() >= 50]
        fact(f"{folder}: median measured wheel speed, commands 0.20-0.30 m/s (range over bins)",
             f"{min(med):.3f}-{max(med):.3f}", "m/s", f"runs/{folder} ({len(run_csvs(folder))} runs), lag {lag} ticks")
    # early rosbags (runs/real_*): /odom twist vs the speed of the /odom pose over 0.5 s
    try:
        from rosbags.highlevel import AnyReader
        from rosbags.typesys import Stores, get_typestore
        store = get_typestore(Stores.ROS2_HUMBLE)
        for bag in sorted(S.RUNS.glob("real_*")):
            with AnyReader([bag], default_typestore=store) as rd:
                con = [c for c in rd.connections if c.topic == "/odom"]
                rows = [(m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, m.pose.pose.position.x,
                         m.pose.pose.position.y, m.twist.twist.linear.x)
                        for m in (rd.deserialize(raw, c.msgtype) for c, _, raw in rd.messages(connections=con))]
            if not rows:
                continue
            a = np.array(sorted(rows))
            if np.abs(a[:, 3]).max() < 0.01:                  # robot never moved in this bag
                continue
            k = max(1, int(round(0.5 / np.median(np.diff(a[:, 0])))))
            sp = np.hypot(a[k:, 1] - a[:-k, 1], a[k:, 2] - a[:-k, 2]) / (a[k:, 0] - a[:-k, 0])
            fact(f"rosbag {bag.name}: /odom twist |v| max / p99", f"{np.abs(a[:, 3]).max():.3f} / "
                 f"{np.percentile(np.abs(a[:, 3]), 99):.3f}", "m/s", f"runs/{bag.name}")
            fact(f"rosbag {bag.name}: /odom pose speed over 0.5 s max / p99", f"{np.nanmax(sp):.3f} / "
                 f"{np.nanpercentile(sp, 99):.3f}", "m/s", f"runs/{bag.name}")
    except ImportError:
        pass
    for folder in ("real", "gazebo"):
        lg, sc = best_lag(folder)
        fact(f"{folder}: best lag (median |meas - cmd|, cmd 0.04-0.17 m/s)", lg, "ticks of 0.05 s",
             "; ".join(f"{k}:{v:.5f}" for k, v in sc.items()))
    # 5. Gazebo log artefact and the residual stats quoted in the notes
    gt = FACTS["residual"]["gazebo_ticks"]
    fact("gazebo eight_rl_lab8: share of zero time steps", round(gt["zero_dt"], 3), "", "runs/gazebo/eight_rl_lab8.csv")
    for tag, fx in (("real sine Nov 24", FACTS["residual"]), ("gazebo eight", FACTS["residual_gazebo"])):
        for k in ("at_edge_v", "at_edge_w", "raw_sat_v", "raw_sat_w", "raw_up_v", "raw_med_v", "raw_med_w", "v_at_cap",
                  "base_v_at_cap", "rms", "rms_lab8", "jitter", "rerun_v_max", "rerun_w_max", "ref_recon_max"):
            fact(f"{tag} rl_lab8 (v1): {k}", float(f"{fx[k]:.5g}"), "", fx["run"])
    fact("gazebo eight lab8: jitter (mean |change of w| per step)", round(FACTS["residual_gazebo"]["jitter_lab8"], 4),
         "rad/s", "runs/gazebo/eight_lab8.csv")
    # 6. policy table in the notes: the npz 'steps' is the best-validation checkpoint, not the training length
    import io
    git = lambda spec: subprocess.run(["git", "-C", str(ROOT), "show", spec], capture_output=True,  # noqa: E731
                                      check=True).stdout
    pols = {p.stem: np.load(p, allow_pickle=True) for p in sorted((ROOT / "policies").glob("*.npz"))}
    for nm in ("rl_lab8", "rl_pp"):
        pols[f"{nm} @{V1_COMMIT} (v1)"] = np.load(io.BytesIO(git(f"{V1_COMMIT}:policies/{nm}.npz")), allow_pickle=True)
    for nm, d in pols.items():
        extra = "; ".join(f"{k}={d[k].item():.4g}" if d[k].dtype.kind == "f" else f"{k}={d[k].item()}"
                          for k in ("dv", "dw", "smooth", "late", "obs_version", "val_rms_cm") if k in d.files)
        fact(f"policy {nm}: checkpoint step (npz 'steps')", int(d["steps"]), "steps", extra)
    for log in sorted((ROOT / "results").glob("*_training_log.csv")):
        fact(f"{log.name}: last logged step", int(pd.read_csv(log).steps.iloc[-1]), "steps", f"results/{log.name}")
    for nm in ("rl_lab8", "rl_pp"):
        lg = pd.read_csv(io.BytesIO(git(f"{V1_COMMIT}:results/{nm}_training_log.csv")))
        fact(f"{nm}_training_log.csv @{V1_COMMIT} (v1): last logged step", int(lg.steps.iloc[-1]), "steps",
             f"git show {V1_COMMIT}:results/{nm}_training_log.csv")
    pd.DataFrame(FACT_ROWS).to_csv(DATA / f"{PFX}facts.csv", index=False)


# ====================================================================== manifest
def robot_bare_manifest(g):
    lab = f"{100 * L_PT:.0f} cm"
    dims = (f"the track ({1000 * 2 * g['half_track']:.0f} mm between the wheels) and caster "
            f"({1000 * -g['caster_x']:.0f} mm behind the axle) dimension lines")
    manifest(f"{PFX}robot_bare", "cropped to the drawing, 4x",
             "The 3D render and the top view of explain_robot.png (no side view) in the same places at the same "
             f"scale, with no words: the one label is '{lab}', the distance from the axle to the tracked point. "
             "Every line stays, so the track and caster dimension lines have no numbers. Transparent; the paper "
             "ring around the tracked point is an empty gap (in the render the line to it stops there).",
             "For the team's own layouts; what each mark means is in explain_robot.png.",
             f"Tracked point {lab} ahead of the axle (the only number shown).",
             "Unlabelled: the violet dot (tracked point), the plus (centre of mass), the dot at the axle centre, "
             f"the white disc (caster), the dashed support triangle, and {dims}.",
             "Sent to the team; the deck's robot slide keeps the labelled figure.")
    manifest(f"{PFX}robot_bare_10cm_only", "cropped to the drawing, 4x",
             f"explain_robot_bare.png without {dims}: the {lab} dimension is the only one left.",
             "For the team's own layouts, when only the distance to the tracked point should be marked.",
             f"Tracked point {lab} ahead of the axle (the only number shown).",
             "As explain_robot_bare.png, less the two dimension lines.",
             "Sent to the team; not used in the deck.")
    manifest(f"{PFX}robot_bare_panels/<panel>", "cropped to each panel, 4x",
             "Each panel of the no-words robot figure on its own, at the same scale: 1_render (3D render with the "
             "line to the tracked point), 2_top (top view, every line), 2_top_10cm_only (top view, the 10 cm "
             "dimension line only).",
             "For placing the panels one at a time.",
             "Same as explain_robot_bare.png.",
             "As explain_robot_bare.png.",
             "Sent to the team; not used in the deck.")


def merge_manifest(after):
    """Put this run's MANIFEST entries into the existing explain_manifest.json (replacing any for the same
    files) right after the entry for `after`, without re-running every figure."""
    p = OUT / f"{PFX}manifest.json"
    files = {e["file"] for e in MANIFEST}
    old = [e for e in json.loads(p.read_text()) if e["file"] not in files]
    i = next(k for k, e in enumerate(old) if e["file"] == f"presentation/out/{after}.png") + 1
    p.write_text(json.dumps(old[:i] + MANIFEST + old[i:], indent=2, ensure_ascii=False) + "\n")


def write_manifest():
    st, dem, bins, g = FACTS["traj"], FACTS["dem"], FACTS["bins"], FACTS["robot"]
    pp, rf, mj = FACTS["pp_star"], FACTS["residual"], FACTS.get("mujoco")
    nm = lambda n: n.replace("_", " ")  # noqa: E731
    dur = ", ".join(f"{nm(n)} {st.loc[n, 'duration_s']:.2f} s / {path_length(traj(n)):.2f} m" for n in GALLERY)
    manifest(f"{PFX}trajectories", "1664x720",
             "The five shared test paths at one common scale (0.5 m grid), coloured by the speed of the tracked "
             "point along the reference; start ring + direction arrow, end square (the eight is a loop: its small "
             "end square sits inside the start ring); slow-copy durations in the subtitles.",
             "One set of paths is shared by every controller; the half star's corners are by far the tightest "
             "turns: the tracked point almost stops and pivots there (radius under "
             f"{100 * st.loc['star', 'tightest_radius_m']:.1f} cm while it still moves faster than 2 cm/s, against "
             f"{100 * st.loc[['eight', 'sine', 'spiral', 'star_round'], 'tightest_radius_m'].min():.1f}-"
             f"{100 * st.loc[['eight', 'sine', 'spiral', 'star_round'], 'tightest_radius_m'].max():.1f} cm on the "
             "other paths).",
             f"{dur}; reference speed up to {st.loc[GALLERY, 'max_speed_mps'].max():.3f} m/s; full star "
             f"{st.loc['star_full', 'duration_s']:.2f} s / {path_length(traj('star_full')):.2f} m.",
             "'star' is the half-size star used from Dec 7 (the full star, 74.7 s, was used on Dec 6 and in "
             "results/difficulty.md). Durations = (rows - 1) x 0.05 s. Radius = speed / turn rate where the point "
             "moves faster than 0.02 m/s (sim/analyze_difficulty.py's definition); at the sharp star's corners it "
             "slows to < 1 mm/s while turning at 1.5 rad/s, so the true radius there is ~0.",
             "Project overview / 'what the robot must do' slide.")
    nrm = dem[dem.version == "normal"]
    over = ", ".join(f"{nm(r.path)} {r.pct_over_0p19:.0f}%" for r in nrm.itertuples())
    over20 = ", ".join(f"{nm(r.path)} {r.pct_over_0p20:.0f}%" for r in nrm.itertuples())
    peaks = ", ".join(f"{nm(r.path)} {r.fastest_wheel_mps:.3f}" for r in nrm.itertuples())
    manifest(f"{PFX}trajectories_bare", '1664x720',
             'The same five paths in the same places as explain_trajectories.png, with no words: no names, durations, colour bar, key, scale bar or note. Kept: the 0.5 m grid, the speed colours, the start ring + arrow and the end square. Transparent background; nothing is drawn inside the start rings.',
             "For the team's own layouts; the meaning of the colours and grid is in explain_trajectories.png.",
             'Same paths and scale as explain_trajectories.png (220 px per metre, 0.5 m grid).',
             'Without its key the colour (speed of the tracked point, 0 to 0.20 m/s) and the grid (0.5 m) are unexplained.',
             "Sent to the team; the deck's task slide keeps the labelled figure.")
    manifest(f"{PFX}trajectories_panels/<i>_<name>", 'varies (each panel at 220 px per metre)',
             'Each path of explain_trajectories_bare.png as its own image (1 eight, 2 spiral, 3 star, 4 star_round, 5 sine), cropped to its panel, transparent, at 4x. All at the same scale, so sizes compare.',
             'For placing the paths one at a time.',
             'Same as explain_trajectories_bare.png.',
             'As explain_trajectories_bare.png.',
             'Sent to the team; not used in the deck.')
    manifest(f"{PFX}demands", "1664x720",
             "For each path, the faster wheel's speed needed to keep the tracked point exactly on the reference, "
             "over time (normal and slow copy), against the 0.22 m/s spec/clip, the ~0.19 m/s measured real top "
             "speed and the 0.17 m/s slow-copy cap; right: peak per path.",
             f"Every normal-speed path asks a wheel for more than the real robot's ~0.19 m/s for "
             f"{nrm.pct_over_0p19.min():.0f}-{nrm.pct_over_0p19.max():.0f}% of the run, peaking at "
             f"{nrm.fastest_wheel_mps.min():.3f}-{nrm.fastest_wheel_mps.max():.3f} m/s; the slow copies cap the need "
             f"at {SLOW_WHEEL:.2f} m/s.",
             f"Peak wheel speed needed (m/s): {peaks}; time above 0.19 m/s: {over}; time above 0.20 m/s: {over20}; "
             f"slow copies peak {dem[dem.version == 'slow'].fastest_wheel_mps.max():.3f} m/s.",
             "Zero-error demand (point exactly on the reference), not what a controller commands. Part of the time "
             "above 0.19 m/s is only just above it (0.19-0.20 m/s: "
             + ", ".join(f"{nm(r.path)} {r.pct_over_0p19 - r.pct_over_0p20:.0f}%" for r in nrm.itertuples())
             + " of the run; straights cruise at 0.193-0.194 m/s); but while the reference is faster than the "
             "wheels the robot cannot catch up, so the lag grows until the path slows down. The 0.19 m/s line is "
             "the measured plateau of explain_wheel_limit, not a spec.",
             "Difficulties slide (why the real robot falls behind) / motivation for the slow copies.")
    real = bins[bins.source == "real"]
    gz = bins[bins.source == "gazebo"]
    hi_r = real[real.cmd_lo >= 0.20]
    lo_r = real[real.cmd_lo < 0.18]
    low_pct = 100 * float((1 - lo_r["median"] / lo_r.cmd_mid).median())
    top_gz = gz.iloc[-1]
    FACTS["wheel"] = dict(real_plateau=(float(hi_r["median"].min()), float(hi_r["median"].max())),
                          real_low_pct=low_pct, gz_top=(float(top_gz.cmd_mid), float(top_gz["median"])),
                          real_runs=int(real.runs.iloc[0]), gz_runs=int(gz.runs.iloc[0]))
    w = FACTS["wheel"]
    lag_r, lag_g = (DT * int(b.lag_ticks.iloc[0]) for b in (real, gz))
    slow_rng = {r["fact"].split(":")[0]: r["value"] for r in FACT_ROWS if "commands 0.20-0.30" in r["fact"]}
    manifest(f"{PFX}wheel_limit", "800x720",
             "Measured vs commanded wheel speed (0.01 m/s bins of the command; median line, 25-75% band) from the "
             f"odometry of the {w['real_runs']} real-robot runs in runs/real (Nov 23 - Dec 9) and the "
             f"{w['gz_runs']} Gazebo runs; y = x reference.",
             f"The real wheels track the command (about {w['real_low_pct']:.0f}% under it) up to ~0.19 m/s and then "
             "level off; Gazebo's keep rising, so Gazebo never shows this limit.",
             f"Real median {w['real_plateau'][0]:.3f}-{w['real_plateau'][1]:.3f} m/s for commands 0.20-0.30 m/s "
             f"(below 0.18 m/s it is ~{w['real_low_pct']:.0f}% under the command); Gazebo median "
             f"{w['gz_top'][1]:.3f} m/s at {w['gz_top'][0]:.3f} m/s commanded.",
             "Odometry-measured (encoders), not ground truth: wheel speeds from logged poses over 0.5 s windows vs "
             f"v_cmd -+ 0.08 w_cmd, shifted by the lag with the smallest median error (real {lag_r:.2f} s, Gazebo "
             f"{lag_g:.2f} s). Only runs/real is plotted; the Dec 8-9 slow-path runs (runs/slower_real, "
             f"runs/slow_uneven) binned the same way level off lower "
             f"({slow_rng.get('slower_real', '?')} / {slow_rng.get('slow_uneven', '?')} m/s), but their high "
             "commands come mostly from catching up, so they are no clean top-speed test. The early rosbags "
             "(runs/real_*) have /odom twist up to 0.26-0.29 m/s, but their odometry pose over 0.5 s tops out at "
             "0.197-0.210 m/s (p99 0.18-0.20): the twist field is noisier than the pose this figure uses.",
             "Difficulties slide (sim-to-real gap: real top speed).")
    manifest(f"{PFX}robot", "1664x720",
             "TurtleBot3 Burger from the MuJoCo model's meshes: shaded 3D render, dimensioned top view (tracked "
             "point, axle, caster, centre of mass, support triangle) and side view (CoM height, forward tip "
             "angle).",
             "The controlled point sits 10 cm ahead of the axle, beyond the robot's nose; the CoM is behind the "
             "axle with no front support, so the robot can pitch onto its nose.",
             f"Model {g['mass']:.2f} kg; {1000 * (g['x_front'] - g['x_back']):.0f} x {1000 * g['width']:.0f} x "
             f"{1000 * g['height']:.0f} mm; track {1000 * 2 * g['half_track']:.0f} mm; wheel radius "
             f"{1000 * g['wheel_r']:.0f} mm; tracked point {1000 * L_PT:.0f} mm ahead of the axle "
             f"({1000 * (L_PT - g['x_front']):.0f} mm past the front edge); caster {1000 * -g['caster_x']:.0f} mm "
             f"behind; CoM {1000 * -g['com_x']:.1f} mm behind the axle, {1000 * g['com_z']:.1f} mm high -> "
             f"{g['tip_fwd_deg']:.1f} deg static forward tip angle.",
             "Simulation model (sim/tb3sim/burger.xml + assets/*.stl), not measured on the real robot. README: "
             "MuJoCo tips at 17.5 deg standing still (18.2 deg from the CoM geometry).",
             "System design slide (the robot and the tracked point).")
    robot_bare_manifest(g)
    sk = FACTS["offset_sketch"]
    manifest(f"{PFX}offset_geometry", "800x720",
             "Sketch of the Lab 8 point-offset law at one instant: robot outline (to scale), tracked point p, "
             "reference point p_d and its velocity, error e, command u = p_d' + k e and its split into forward "
             "speed v and sideways l*omega; equations underneath.",
             "Because the point is ahead of the axle it can be pushed in any direction: forward with v, sideways "
             "by turning (l*omega), so a simple linear law tracks it.",
             "l = 0.10 m, k = 1 1/s (k1 = k2), v clipped to +-0.22 m/s, omega to +-2.0 rad/s.",
             "Pose, error and arrow lengths chosen for legibility (error exaggerated; arrows = 1 s of motion); the "
             "arrows are computed with controllers.lab8_point_offset.",
             "Controller explainer (Lab 8 baseline).")
    manifest(f"{PFX}pure_pursuit", "1664x720",
             "Left: pure-pursuit geometry on the centre path (carrot 0.4 s ahead, L_d, y_b, steering arc) with the "
             "control law. Right: half star, tracked-point paths of Lab 8 and pure pursuit in an ideal-unicycle "
             "simulation, with the centre reference and where it backs up.",
             "In an ideal-unicycle simulation of the half star, pure pursuit (which steers the robot centre, and "
             "must back the centre up at the sharp corners) lets the tracked point swing up to "
             f"{100 * pp['max_pp']:.0f} cm off the path after corners, while Lab 8 stays within "
             f"{100 * pp['max_lab8']:.1f} cm."
             + (f" The repo's MuJoCo model gives the same picture (RMS {100 * mj[('pp', 'star')]['rms']:.2f} vs "
                f"{100 * mj[('lab8', 'star')]['rms']:.2f} cm)." if mj else ""),
             f"Simulated RMS: Lab 8 {100 * pp['rms_lab8']:.2f} cm (max {100 * pp['max_lab8']:.2f}), pure pursuit "
             f"{100 * pp['rms_pp']:.2f} cm (max {100 * pp['max_pp']:.2f} at t = {pp['t_max_pp']:.2f} s); centre "
             f"reference backs up {100 * pp['back_frac']:.1f}% of the time; tau 0.4 s, k_v 4 1/s, L_d >= 0.05 m."
             + (f" MuJoCo (on the figure as a note): Lab 8 {100 * mj[('lab8', 'star')]['rms']:.2f} cm (max "
                f"{100 * mj[('lab8', 'star')]['max']:.2f}), pure pursuit {100 * mj[('pp', 'star')]['rms']:.2f} cm "
                f"(max {100 * mj[('pp', 'star')]['max']:.2f}); star_round {100 * mj[('lab8', 'star_round')]['rms']:.2f}"
                f" / {100 * mj[('pp', 'star_round')]['rms']:.2f} cm." if mj else ""),
             "Simulation (ideal unicycle: no delay, wheels capped at 6.9 rad/s = 0.228 m/s), not a robot run; it "
             "reproduces the 'ideal' row of results/difficulty.md to 0.01 cm (data/explain_facts.csv). The left "
             "panel is a sketch with an exaggerated lookahead (simulated median 6-8 cm)."
             + (" The MuJoCo note is the repo's own model (tb3sim MjxBurger, run here, one env on CPU): Lab 8's "
                "error grows there, pure pursuit's hardly changes. LAB_GUIDE.md:266-267 lists the half star as "
                "'MuJoCo 0.43 / 5.35', which are the ideal-unicycle values; do not quote those as MuJoCo."
                if mj else ""),
             "Controller explainer (pure pursuit) / difficulties (corners).")
    manifest(f"{PFX}residual_idea", "1664x600",
             "Real robot, sine path, Nov 24, first residual policy: Lab 8 base command recomputed from the log, "
             "the allowed band (base +- 0.05 m/s, +- 0.5 rad/s) and the final command that was sent.",
             "The residual policy can only nudge Lab 8 within a small band; this first policy pinned its output to "
             "the band edges most of the time and tracked worse than Lab 8 alone on that day.",
             f"At a band edge: v {100 * rf['at_edge_v']:.0f}%, omega {100 * rf['at_edge_w']:.0f}% of steps; the "
             f"network's own output is beyond +-1 on the same share ({100 * rf['raw_sat_v']:.0f}% / "
             f"{100 * rf['raw_sat_w']:.0f}%, median |a_v| {rf['raw_med_v']:.1f}; it asks for more speed on "
             f"{100 * rf['raw_up_v']:.0f}% of steps); RMS {rf['rms']:.2f} cm (other run that day "
             f"{rf['rms_same_day'][0]:.2f} cm) vs Lab 8 alone {rf['rms_lab8']:.2f} cm; policy re-run reproduces "
             f"the log to {rf['rerun_v_max']:.1e} m/s, {rf['rerun_w_max']:.1e} rad/s.",
             "First (Nov 24) policy only; later policies (Dec 6 Optuna/late-data, Dec 9 retrain) are not shown. "
             "Single runs (2 RL, 1 Lab 8 on this path that day). The Lab 8 line is recomputed on the poses the "
             "robot actually had, not a Lab 8-only run. v at the 0.22 m/s cap on "
             f"{100 * rf['v_at_cap']:.0f}% of steps (Lab 8's own command on {100 * rf['base_v_at_cap']:.0f}%).",
             "Controller explainer (residual RL) / difficulties (sim-to-real).")
    (OUT / f"{PFX}manifest.json").write_text(json.dumps(MANIFEST, indent=2, ensure_ascii=False) + "\n")


# ====================================================================== main
def main():
    stats = trajectory_stats()
    FACTS["traj"] = stats
    fig_trajectories(stats)
    fig_trajectories(stats, no_words=True)
    fig_trajectory_panels()
    dem = demand_table()
    FACTS["dem"] = dem
    fig_demands(dem)
    bins = wheel_bins()
    FACTS["bins"] = bins
    fig_wheel_limit(bins)
    g = robot_geometry()
    FACTS["robot"] = g
    fig_robot(g)
    fig_robot_bare(g)
    fig_offset_geometry(g)
    fig_pure_pursuit(g)
    res, rfx = residual_reconstruction()
    rfx["gazebo_ticks"] = gazebo_double_tick_check()
    _, gfx = residual_reconstruction("gazebo/eight_rl_lab8", same_day=(), lab8="gazebo/eight_lab8")
    lab8_w = pd.read_csv(S.RUNS / "gazebo" / "eight_lab8.csv").w_cmd.values
    gfx["jitter_lab8"] = float(np.abs(np.diff(lab8_w)).mean())
    FACTS["residual_gazebo"] = gfx
    FACTS["residual"] = rfx
    fig_residual(res, rfx)
    cross_checks()
    write_manifest()


if __name__ == "__main__":
    if sys.argv[1:] == ["trajectories_bare"]:     # only the no-words gallery and its per-path images
        fig_trajectories(trajectory_stats(), no_words=True)
        fig_trajectory_panels()
    elif sys.argv[1:] == ["robot_bare"]:        # only the no-words robot render + top view (and its manifest)
        g = robot_geometry()
        fig_robot_bare(g)
        robot_bare_manifest(g)
        merge_manifest(after=f"{PFX}robot")
    elif sys.argv[1:]:                            # a typo must not silently rewrite every figure
        sys.exit(f"unknown option(s) {sys.argv[1:]}: use trajectories_bare, robot_bare or nothing (all figures)")
    else:
        main()
