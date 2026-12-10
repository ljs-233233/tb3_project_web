"""Uneven terrain, IMU and tip-over safety figures (domain prefix: terrain_).

    python3 presentation/figures/fig_terrain.py            # every figure
    python3 presentation/figures/fig_terrain.py course tip # only some (names: FIGURES at the bottom)

Sources (all read-only): courses/course2.npz (printed course, 5 mm height grid),
sim/tb3sim/terrain.py (generator, placement, height lookup), tip_guard.py (tipping model),
runs/slow_uneven + runs/slower_real (+ one uneven run filed in runs/real) for the real
robot, SYSTEM_SUMMARY.md (shortened-run terrain table), results/*v5* (terrain-trained RL).
Real-robot error = RMS of the point 0.10 m ahead of the robot vs the reference, from the
odometry pose the controller used (S.load_run), over t <= the reference duration.
Derived tables: presentation/data/terrain_*.csv. Nothing outside presentation/ is written
(bytecode writing is switched off before the repo modules are imported).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True                     # never write __pycache__ into sim/ or ros2_ws/

import importlib.util  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = S.ROOT
sys.path.insert(0, str(ROOT / "sim"))
from tb3sim import terrain as T  # noqa: E402  (numpy / scipy only)

PX = S.pt
FS = S.FS
SEQ = LinearSegmentedColormap.from_list("seq_blue", S.SEQ_BLUE)


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TG = _load_module("tip_guard", ROOT / "ros2_ws/src/tb3_tracking/tb3_tracking/tip_guard.py")


def halo(w=4, color=None):
    return [pe.withStroke(linewidth=PX(w), foreground=color or S.PAPER)]


def note(ax_or_fig, x, y, text, size=None, color=None, ha="left", va="top", transform=None, **kw):
    """Small caveat / annotation text in TEXT2 (never a series colour)."""
    tr = transform if transform is not None else getattr(ax_or_fig, "transAxes", None)
    return ax_or_fig.text(x, y, text, fontsize=PX(size or FS["note"]), color=color or S.TEXT2,
                          ha=ha, va=va, transform=tr, **kw)


# ============================================================ course data
def load_course(name="course2"):
    d = np.load(ROOT / "courses" / f"{name}.npz")
    h = d["h"].astype(float)
    res = float(d["res"])
    base = float(d["base"])
    starts = {str(n): np.asarray(s, float) for n, s in zip(d["names"], d["starts"])}
    over = {str(n): float(f) for n, f in zip(d["names"], d["over_terrain"])}
    info = {k[5:]: d[k].item() for k in d.files if k.startswith("info_")}
    return dict(h=h, res=res, base=base, tiles=tuple(int(t) for t in d["tiles"]), tile=float(d["tile"]),
                starts=starts, over=over, info=info, size=(h.shape[1] - 1) * res)


def course_arrays(c, pad=3.0):
    """(h, res, x0, y0) on the fine 5 mm grid, course frame, printed base included, flat floor around."""
    m = int(round(pad / c["res"]))
    hw = np.zeros((c["h"].shape[0] + 2 * m, c["h"].shape[1] + 2 * m))
    hw[m:m + c["h"].shape[0], m:m + c["h"].shape[1]] = c["h"] + c["base"]
    return (hw, c["res"], -m * c["res"], -m * c["res"])


def placed_path(traj_name, start, l_point=S.L_POINT):
    """Reference of the tracked point, placed as terrain.place_path does: robot at start
    (x, y, yaw), its point l_point ahead on the path start, path rotated to the heading."""
    ref = np.load(ROOT / "trajectories" / f"{traj_name}.npz")["ref"].astype(float)
    th = start[2]
    phi = th - ref[0, 4]
    start_pt = start[:2] + l_point * np.array([np.cos(th), np.sin(th)])
    r = T.transform_ref(ref, phi, start_pt - T.transform_ref(ref[:1], phi, np.zeros(2))[0, :2])
    return r


def slope_deg(h, res):
    gy, gx = np.gradient(h, res)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def convex_curvature(h, res):
    """Most convex principal curvature (1/m, >= 0), exactly as terrain.patch_stats."""
    gy, gx = np.gradient(h, res)
    hyy, hyx = np.gradient(gy, res)
    hxy, hxx = np.gradient(gx, res)
    tr, det = hxx + hyy, hxx * hyy - 0.5 * (hxy + hyx) ** 2
    lam_min = tr / 2 - np.sqrt(np.maximum(tr ** 2 / 4 - det, 0.0))
    return np.maximum(-lam_min, 0.0)


TRAJ_ORDER = ["sine", "eight", "spiral", "star"]


def metre_axes(ax, lo=0.0, hi=2.5, step=0.5):
    ax.set_xticks(np.arange(lo, hi + 1e-9, step))
    ax.set_yticks(np.arange(lo, hi + 1e-9, step))
    ax.set_aspect("equal")
    ax.grid(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def draw_tiles(ax, c, color=None, lw=1.2, alpha=0.85):
    n = c["tiles"][0]
    L = c["size"]
    for k in range(n + 1):
        ax.plot([k * c["tile"]] * 2, [0, L], color=color or S.PAPER, lw=PX(lw), alpha=alpha, zorder=3,
                solid_capstyle="butt")
        ax.plot([0, L], [k * c["tile"]] * 2, color=color or S.PAPER, lw=PX(lw), alpha=alpha, zorder=3,
                solid_capstyle="butt")


# ============================================================ 1. course map
def _course_image(ax, c, contours=True, tiles=True, alpha=1.0):
    H = (c["h"] + c["base"]) * 1000.0                      # mm above the floor (the printed surface)
    L = c["size"]
    im = ax.imshow(H, origin="lower", extent=[0, L, 0, L], cmap=SEQ, vmin=0, vmax=100,
                   interpolation="bilinear", zorder=1, alpha=alpha)
    if contours:
        g = np.linspace(0, L, H.shape[0])
        ax.contour(g, g, H, levels=np.arange(10, 100, 10), colors=[S.PAPER], linewidths=PX(1.0),
                   alpha=0.6, zorder=2)
    if tiles:
        draw_tiles(ax, c, color=S.PAPER, lw=1.0, alpha=0.45)
    ax.plot([0, L, L, 0, 0], [0, 0, L, L, 0], color=S.TEXT2, lw=PX(1.5), zorder=4, solid_capstyle="butt")
    return im


def _start_marker(ax, s, arrow=0.17, size=13):
    ax.annotate("", xy=(s[0] + arrow * np.cos(s[2]), s[1] + arrow * np.sin(s[2])), xytext=(s[0], s[1]),
                arrowprops=dict(arrowstyle="-|>", color=S.TEXT, lw=PX(2.5), mutation_scale=PX(20),
                                shrinkA=0, shrinkB=0), zorder=8)
    ax.scatter([s[0]], [s[1]], s=PX(size) ** 2, color=S.TEXT, edgecolor=S.PAPER, linewidth=PX(2), zorder=9)


def _colorbar(fig, im, rect, label="height above floor (mm)"):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_ticks([0, 20, 40, 60, 80, 100])
    cb.ax.tick_params(length=0, labelsize=PX(FS["tick"]))
    cb.set_label(label, color=S.TEXT2, fontsize=PX(FS["label"]))
    for lv in range(10, 100, 10):
        cb.ax.axhline(lv, color=S.PAPER, lw=PX(1), alpha=0.8)
    return cb


def fig_course():
    """Top view of the printed course: height, 10 mm contours, tile grid, the four start poses."""
    c = load_course()
    fig = plt.figure(figsize=(800 / 100, 720 / 100))
    ax = fig.add_axes([0.115, 0.18, 0.665, 0.80])
    im = _course_image(ax, c)
    iy, ix = np.unravel_index(np.argmax(c["h"]), c["h"].shape)          # the peak
    px_, py_ = ix * c["res"], iy * c["res"]
    ax.scatter([px_], [py_], marker="^", s=PX(14) ** 2, color=S.PAPER, edgecolor=S.TEXT, linewidth=PX(2), zorder=7)
    ax.text(px_ + 0.08, py_ + 0.03, f"{(c['h'].max() + c['base']) * 1000:.0f} mm", fontsize=PX(FS["legend"]),
            color=S.TEXT, ha="left", va="bottom", zorder=7, path_effects=halo(5))
    offs = {"sine": (0.07, -0.05, "left", "top"), "eight": (-0.06, 0.12, "left", "bottom"),
            "spiral": (0.09, 0.0, "left", "center"), "star": (0.0, 0.12, "center", "bottom")}
    for name in TRAJ_ORDER:
        s = c["starts"][name]
        _start_marker(ax, s)
        dx, dy, ha, va = offs[name]
        ax.text(s[0] + dx, s[1] + dy, name, fontsize=PX(FS["legend"]), color=S.TEXT, ha=ha, va=va, zorder=10,
                path_effects=halo(6))
    ax.set_xlim(-0.42, 2.92)
    ax.set_ylim(-0.42, 2.92)
    metre_axes(ax, 0, 2.5, 0.5)
    ax.set_xlabel("x (m, course frame)")
    ax.set_ylabel("y (m)")
    _colorbar(fig, im, [0.835, 0.30, 0.03, 0.62])
    note(fig, 0.115, 0.018, "grid = 10 × 10 printed tiles of 250 mm · contours every 10 mm\n"
         "dot + arrow = robot start pose (on flat floor) for each trajectory", size=FS["small"], va="bottom",
         transform=fig.transFigure, linespacing=1.3)
    S.save(fig, "terrain_course")


def fig_course_paths():
    """Small multiples: each shared trajectory placed at its recorded start pose on course2."""
    c = load_course()
    W, Hpx = 1664, 600
    fig = plt.figure(figsize=(W / 100, Hpx / 100))
    xl, yl = (-0.25, 3.28), (-0.25, 3.16)
    pw = 342                                   # panel width, slide px (equal aspect sets the height)
    ph = pw * (yl[1] - yl[0]) / (xl[1] - xl[0])
    left, gap = 70, 24
    bottom = 148
    im = None
    for k, name in enumerate(TRAJ_ORDER):
        ax = fig.add_axes([(left + k * (pw + gap)) / W, bottom / Hpx, pw / W, ph / Hpx])
        im = _course_image(ax, c, contours=True, tiles=True)
        s = c["starts"][name]
        traj_file = "star_full" if name == "star" else name
        r = placed_path(traj_file, s)
        ax.plot(r[:, 0], r[:, 1], color=S.TEXT, lw=PX(2.4), zorder=6, path_effects=halo(5.5))
        _start_marker(ax, s, arrow=0.2, size=12)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        metre_axes(ax, 0, 2.5, 1.0)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("y (m)")
        ax.set_xlabel("x (m)", labelpad=PX(2))
        title = "star (2.7 m original)" if name == "star" else name
        ax.set_title(f"{title} · {c['over'][name] * 100:.0f} % over terrain", fontsize=PX(FS["legend"]), loc="left",
                     pad=PX(8))
    cx = left + 4 * (pw + gap) + 4
    _colorbar(fig, im, [cx / W, (bottom + 0.08 * ph) / Hpx, 14 / W, 0.84 * ph / Hpx])
    note(fig, left / W, 0.012, "Path = reference of the point 0.10 m ahead of the robot; dot + arrow = robot start "
         "pose from courses/course2.npz.\nThe star start was planned for the original 2.7 m star (drawn); the "
         "half-size star used on the robot runs 98 % over terrain from the same start.", size=FS["small"],
         va="bottom", transform=fig.transFigure, linespacing=1.3)
    S.save(fig, "terrain_course_paths")


# ============================================================ 2. slope and curvature
def fig_slope():
    """Slope magnitude (deg) and convex curvature (1/m) of course2, with the design limits."""
    c = load_course()
    h, res, L = c["h"], c["res"], c["size"]
    sl = slope_deg(h, res)
    kap = convex_curvature(h, res)
    W, Hpx = 1664, 720
    fig = plt.figure(figsize=(W / 100, Hpx / 100))
    msz = 460                                            # map size, slide px
    bottom = 158
    x1 = 78
    x2 = x1 + msz + 145
    x3 = x2 + msz + 205
    maps = []
    ax1 = fig.add_axes([x1 / W, bottom / Hpx, msz / W, msz / Hpx])
    im1 = ax1.imshow(sl, origin="lower", extent=[0, L, 0, L], cmap=SEQ, vmin=0, vmax=15, interpolation="bilinear")
    g = np.linspace(0, L, h.shape[0])
    ax1.contour(g, g, sl, levels=[5, 10], colors=[S.PAPER], linewidths=PX(1.2), alpha=0.85)
    ax1.contour(g, g, sl, levels=[14.0], colors=[S.CRITICAL], linewidths=PX(2.5))
    iy, ix = np.unravel_index(np.argmax(sl), sl.shape)
    ax1.scatter([ix * res], [iy * res], marker="o", s=PX(12) ** 2, facecolor="none", edgecolor=S.TEXT,
                linewidth=PX(2.5), zorder=5)
    ax1.text(ix * res - 0.02, iy * res - 0.12, f"max {sl.max():.1f}°", fontsize=PX(FS["legend"]), color=S.TEXT,
             ha="right", va="top", path_effects=halo(5), zorder=6)
    ax1.set_title("Slope", loc="left")
    maps.append((ax1, im1, "slope (deg)", [0, 5, 10, 15]))
    ax2 = fig.add_axes([x2 / W, bottom / Hpx, msz / W, msz / Hpx])
    im2 = ax2.imshow(kap, origin="lower", extent=[0, L, 0, L], cmap=SEQ, vmin=0, vmax=2.0, interpolation="bilinear")
    iy, ix = np.unravel_index(np.argmax(kap), kap.shape)
    ax2.scatter([ix * res], [iy * res], marker="o", s=PX(12) ** 2, facecolor="none", edgecolor=S.TEXT,
                linewidth=PX(2.5), zorder=5)
    ax2.text(ix * res - 0.10, iy * res - 0.13, f"max {kap.max():.2f} /m", fontsize=PX(FS["legend"]), color=S.TEXT,
             ha="center", va="top", path_effects=halo(5), zorder=6)
    ax2.set_title("Convex (crest) curvature", loc="left")
    maps.append((ax2, im2, "curvature (1/m)", [0, 0.5, 1.0, 1.5, 2.0]))
    for ax, im, lab, ticks in maps:
        ax.plot([0, L, L, 0, 0], [0, 0, L, L, 0], color=S.TEXT2, lw=PX(1.5), solid_capstyle="butt")
        ax.set_xlim(-0.03, L + 0.03)
        ax.set_ylim(-0.03, L + 0.03)
        metre_axes(ax, 0, 2.5, 0.5)
        ax.set_xlabel("x (m)")
        p = ax.get_position()
        cax = fig.add_axes([p.x1 + 12 / W, p.y0 + 0.06 * p.height, 14 / W, 0.88 * p.height])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_visible(False)
        cb.set_ticks(ticks)
        cb.ax.tick_params(length=0, labelsize=PX(FS["tick"]))
        cb.set_label(lab, color=S.TEXT2, fontsize=PX(FS["label"]))
    ax1.set_ylabel("y (m)")
    ax2.set_yticklabels([])
    # histogram of slope over the course area
    ax3 = fig.add_axes([x3 / W, bottom / Hpx, (W - x3 - 24) / W, msz / Hpx])
    bins = np.arange(0, 16, 1.0)
    cnt, _ = np.histogram(sl.ravel(), bins=bins)
    frac = cnt / sl.size * 100
    ax3.bar(bins[:-1] + 0.5, frac, width=0.84, color=S.BLUE, zorder=2)
    ax3.axvline(15, color=S.CRITICAL, lw=PX(2.5), zorder=3)
    ax3.text(14.55, 0.5 * frac.max(), "design limit 15°", fontsize=PX(FS["legend"]), color=S.TEXT2, ha="right",
             va="center", rotation=90)
    ax3.set_xlim(0, 16)
    ax3.set_ylim(0, 25)
    ax3.set_yticks([0, 5, 10, 15, 20, 25])
    ax3.set_xticks([0, 5, 10, 15])
    ax3.set_xlabel("slope (deg)")
    ax3.set_ylabel("share of course area (%)")
    ax3.set_title("Slope distribution", loc="left")
    S.clean_axes(ax3, "y")
    f10, f12, f14 = ((sl >= a_).mean() * 100 for a_ in (10, 12, 14))
    ax3.text(0.86, 0.99, f"≥ 10°: {f10:.1f} %\n≥ 12°: {f12:.1f} %\n≥ 14°: {f14:.2f} %", transform=ax3.transAxes,
             fontsize=PX(FS["legend"]), color=S.TEXT2, ha="right", va="top", linespacing=1.4)
    note(fig, x1 / W, 0.012,
         "Red line: slope ≥ 14° (design limit 15°). White lines: 5° and 10°. Ring: steepest / sharpest point. "
         "courses/course2.npz, 5 mm grid.\n"
         "The curvature limit (2 /m) keeps a crest between the wheels from touching the base plate, "
         "which is only 8-10 mm above the ground.", size=FS["small"], va="bottom", transform=fig.transFigure,
         linespacing=1.35)
    pd.DataFrame(dict(slope_bin_lo_deg=bins[:-1], share_of_area_pct=np.round(frac, 4))).to_csv(
        S.DATA / "terrain_slope_hist.csv", index=False)
    S.save(fig, "terrain_slope")


# ============================================================ 3. 3D render
def fig_3d(exag=5.0):
    """Shaded 3D surface of course2 (2 cm grid, as in the simulation), heights x exag."""
    from matplotlib.colors import LightSource
    c = load_course()
    step = 4                                              # 5 mm -> 2 cm (the simulation's height-field cell)
    H = (c["h"] + c["base"])[::step, ::step]
    n = H.shape[0]
    g = np.arange(n) * c["res"] * step
    X, Y = np.meshgrid(g, g)
    Z = H * exag
    fig = plt.figure(figsize=(800 / 100, 720 / 100))
    ax = fig.add_axes([-0.08, -0.10, 1.16, 1.10], projection="3d")
    ls = LightSource(azdeg=300, altdeg=35)
    shade = ls.hillshade(Z, vert_exag=1.0, dx=c["res"] * step, dy=c["res"] * step)   # 0..1, hue kept below
    base = SEQ(np.clip(H * 1000 / 100.0, 0, 1))
    rgb = base.copy()
    rgb[..., :3] = base[..., :3] * (0.72 + 0.28 * shade[..., None])
    ax.plot_surface(X, Y, Z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    L = c["size"]
    # tile seams (every 250 mm) drawn on the surface
    k = int(round(c["tile"] / (c["res"] * step)))
    for i in range(0, n, k):
        ax.plot(g, np.full(n, g[i]), Z[i, :] + 0.002, color=S.PAPER, lw=PX(0.9), alpha=0.75)
        ax.plot(np.full(n, g[i]), g, Z[:, i] + 0.002, color=S.PAPER, lw=PX(0.9), alpha=0.75)
    ax.set_box_aspect((L, L, float(Z.max())), zoom=1.32)
    ax.view_init(elev=30, azim=-58)
    ax.text(L / 2, -0.22, 0, f"{L:.1f} m", fontsize=PX(FS["legend"]), color=S.TEXT2, ha="center", va="center")
    ax.text(L + 0.22, L / 2, 0, f"{L:.1f} m", fontsize=PX(FS["legend"]), color=S.TEXT2, ha="center", va="center")
    ax.set_axis_off()
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_zlim(0, float(Z.max()))
    fig.text(0.05, 0.955, "Vertical exaggeration ×5", fontsize=PX(FS["legend"]), color=S.TEXT, ha="left", va="top",
             fontweight="semibold")
    note(fig, 0.05, 0.905, f"course2: {L:.1f} m × {L:.1f} m, 10 × 10 tiles (lines), peak "
         f"{(c['h'].max() + c['base']) * 1000:.0f} mm,\nmax slope {c['info']['max_slope_deg']:.1f}° "
         "(true scale); drawn on the 2 cm simulation grid", size=FS["small"], transform=fig.transFigure,
         linespacing=1.35)
    S.save(fig, "terrain_3d")


# ============================================================ main
FIGURES = {
    "course": fig_course,
    "course_paths": fig_course_paths,
    "slope": fig_slope,
    "3d": fig_3d,
}


def main(argv):
    names = argv or list(FIGURES)
    for n in names:
        FIGURES[n]()
        print("done", n, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
