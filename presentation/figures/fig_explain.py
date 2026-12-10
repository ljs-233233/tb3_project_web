"""Explainer figures: shared test paths, wheel-speed demands, the robot, the control-law
geometry (Lab 8 point offset, pure pursuit) and the residual-RL band.

    python3 presentation/figures/fig_explain.py          # all figures (about 2-4 min, CPU)

Writes presentation/out/explain_*.png (2x slide size), presentation/data/explain_*.csv
(derived tables) and presentation/out/explain_manifest.json is written by hand-checked
code at the end (numbers recomputed every run). Deterministic: no randomness anywhere.

Data used (read-only): trajectories/*.npz, sim/tb3sim/burger.xml + assets/*.stl,
runs/gazebo/*.csv, runs/real/*.csv, the first residual policy (policies/rl_lab8.npz as
committed in 6c32ea0, Nov 24, read with `git show`), and the controller code in
ros2_ws/src/tb3_tracking (imported, never modified).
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
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle, Arc  # noqa: E402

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


def fig_trajectories(stats):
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
        ax = axes[n]
        d = D[n]
        x0, x1, y0, y1 = ext[n]
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        # 0.5 m floor grid, anchored at the start point
        for gx in np.arange(math.ceil(x0 / 0.5) * 0.5, x1, 0.5):
            ax.axvline(gx, color=S.GRID, lw=S.pt(1.5), zorder=0)
        for gy in np.arange(math.ceil(y0 / 0.5) * 0.5, y1, 0.5):
            ax.axhline(gy, color=S.GRID, lw=S.pt(1.5), zorder=0)
        sp = np.hypot(d["xdot"], d["ydot"])
        colored_line(ax, d["x"], d["y"], sp, cmap, norm, lw_px=4.5)
        # start: ring + heading arrow (every path starts at the origin heading +x); end: square
        ax.scatter([d["x"][-1]], [d["y"][-1]], s=S.pt(13) ** 2, marker="s", facecolor=S.TEXT,
                   edgecolor=S.PAPER, linewidths=S.pt(2), zorder=7)
        ax.scatter([0], [0], s=S.pt(17) ** 2, marker="o", facecolor=S.PAPER, edgecolor=S.TEXT,
                   linewidths=S.pt(3), zorder=8)
        arrow(ax, (0.03, 0.0), (0.20, 0.0), color=S.TEXT, lw_px=3, head_px=15, z=8)
        tx, ty = ax._title_xy
        note(fig, tx, ty, names[n], size=26, color=S.TEXT, fontweight="semibold")
        note(fig, tx, ty + 34, sub[n], size=22)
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
                if ver == "normal":
                    ax.text(i, y + 0.011, f"{y:.3f}", ha="center", va="bottom",
                            fontsize=S.pt(22), color=S.TEXT, zorder=6)
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["eight", "sine", "spiral", "star", "star_\nround"], fontsize=S.pt(22))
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
def speed_pairs(folder, lag, k=10):
    """Per run and wheel: commanded wheel speed (v_cmd -+ 0.08 w_cmd, averaged over a 0.5 s
    window shifted `lag` control ticks earlier) and measured wheel speed (from the logged
    odometry pose over the 0.5 s window)."""
    C, M = [], []
    for f in sorted((S.RUNS / folder).glob("*.csv")):
        df = pd.read_csv(f)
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


def wheel_bins():
    rows = []
    for folder, lag in (("real", 4), ("gazebo", 2)):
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
    ax.text(0.064, 0.296,
            "Median (dots) and middle 50% (band)\nper 0.01 m/s bin of the command;\n"
            "both wheels, 0.5 s windows of the\nlogged odometry pose; command\n"
            "shifted by the best-fit lag\n(real 0.20 s, Gazebo 0.10 s)",
            ha="left", va="top", fontsize=S.pt(22), color=S.TEXT2, linespacing=1.25)
    S.save(fig, f"{PFX}wheel_limit")


# ====================================================================== main
def main():
    stats = trajectory_stats()
    FACTS["traj"] = stats
    fig_trajectories(stats)
    dem = demand_table()
    FACTS["dem"] = dem
    fig_demands(dem)
    bins = wheel_bins()
    FACTS["bins"] = bins
    fig_wheel_limit(bins)


if __name__ == "__main__":
    main()
