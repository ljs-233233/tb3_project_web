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
def fig_3d(exag=5.0, rect=(-0.035, -0.10, 1.06, 1.14), elev=34, zoom=0.95):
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
    ax = fig.add_axes(list(rect), projection="3d")
    ls = LightSource(azdeg=300, altdeg=35)
    shade = ls.hillshade(Z, vert_exag=1.0, dx=c["res"] * step, dy=c["res"] * step)   # 0..1, hue kept below
    base = SEQ(np.clip(H * 1000 / 100.0, 0, 1))
    rgb = base.copy()
    rgb[..., :3] = base[..., :3] * (0.80 + 0.20 * shade[..., None])
    ax.plot_surface(X, Y, Z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    L = c["size"]
    # tile seams (every 250 mm) drawn on the surface. 250 mm is 12.5 cells of the 2 cm grid, so take the seams
    # (and the outer edges) from the 5 mm grid, where a tile is exactly 50 cells (as in terrain.export_tiles)
    Zf = (c["h"] + c["base"]) * exag
    gf = np.arange(Zf.shape[0]) * c["res"]
    k = int(round(c["tile"] / c["res"]))
    assert abs(k * c["res"] - c["tile"]) < 1e-9 and (Zf.shape[0] - 1) % k == 0
    for i in range(0, Zf.shape[0], k):
        ax.plot(gf, np.full_like(gf, gf[i]), Zf[i, :] + 0.002, color=S.PAPER, lw=PX(0.9), alpha=0.75)
        ax.plot(np.full_like(gf, gf[i]), gf, Zf[:, i] + 0.002, color=S.PAPER, lw=PX(0.9), alpha=0.75)
    ax.set_box_aspect((L, L, float(Z.max())), zoom=zoom)
    ax.view_init(elev=elev, azim=-58)
    ax.text(L / 2, -0.25, 0, f"{L:.1f} m", fontsize=PX(FS["legend"]), color=S.TEXT2, ha="center", va="center")
    ax.text(L + 0.25, L / 2, 0, f"{L:.1f} m", fontsize=PX(FS["legend"]), color=S.TEXT2, ha="center", va="center")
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


# ============================================================ 4. tipping physics (tip_guard model)
G = TG.G


def grav_downhill(theta_deg):
    """IMU gravity direction (robot frame) on a nose-down slope of theta degrees."""
    th = np.radians(theta_deg)
    return np.array([np.sin(th), 0.0, -np.cos(th)])


def brake_limit(theta_deg, com_x=TG.COM_X, margin=0.0):
    """Largest braking deceleration (m/s^2) that keeps the tipping point `margin` m behind the
    wheel contact (front edge) on a nose-down slope: tip_guard.tipping_point solved for a_x."""
    th = np.radians(theta_deg)
    return G * ((-com_x - margin) * np.cos(th) / TG.COM_Z - np.sin(th))


def guard_decel(theta_deg, v_prev=0.2):
    """Deceleration the tip guard actually allows for a full stop command (tip_guard.limit)."""
    v, _ = TG.limit(0.0, 0.0, v_prev, grav_downhill(theta_deg))
    return -(float(v) - v_prev) / TG.DT


def tip_angle(com_x=TG.COM_X, margin=0.0):
    return float(np.degrees(np.arctan((-com_x - margin) / TG.COM_Z)))


def _schematic(ax, theta=12.0, a_brake=1.6):
    """Side view of the Burger on a nose-down slope, to scale (cm). Geometry: burger.xml (chassis box,
    lidar, wheel r 3.3 cm, caster r 1 cm at 8.1 cm behind the axle); CoM: tip_guard.py."""
    th = np.radians(theta)
    c, s_ = np.cos(-th), np.sin(-th)

    def W(x, z):                                   # robot/slope frame (cm) -> drawing frame
        x, z = np.atleast_1d(x).astype(float), np.atleast_1d(z).astype(float)
        return c * x - s_ * z, s_ * x + c * z
    # ground: filled wedge under the slope line
    gx, gz = W(np.array([-30.0, 30.0]), np.array([0.0, 0.0]))
    ax.fill([gx[0], gx[1], gx[1], gx[0]], [gz[0], gz[1], -40, -40], color=S.PAPER2, lw=0, zorder=0)
    ax.plot(gx, gz, color=S.TEXT2, lw=PX(2.0), zorder=1)
    # chassis box + lidar, wheel, caster (burger.xml)
    for (x0, x1, z0, z1) in ((-10.2, 3.8, 2.3, 16.3), (-6.7, 0.3, 16.3, 19.3)):
        bx, bz = W(np.array([x0, x1, x1, x0, x0]), np.array([z0, z0, z1, z1, z0]))
        ax.fill(bx, bz, color=S.CARD, zorder=1)
        ax.plot(bx, bz, color=S.AXIS, lw=PX(1.6), zorder=2)
    t = np.linspace(0, 2 * np.pi, 90)
    for (cx_, cz_, r, col) in ((0.0, 3.3, 3.3, S.REF), (0.0, 3.3, 1.0, S.PAPER2), (-8.1, 1.0, 1.0, S.REF)):
        wx, wz = W(cx_ + r * np.cos(t), cz_ + r * np.sin(t))
        ax.fill(wx, wz, color=col, zorder=3)
    # support base: caster contact -> wheel contact
    sx, sz = W(np.array([-8.1, 0.0]), np.array([0.0, 0.0]))
    ax.plot(sx, sz, color=S.TEXT, lw=PX(7), zorder=4, solid_capstyle="butt")
    # lines of action through the CoM: weight only, and weight + braking
    cxm, czm = TG.COM_X * 100, TG.COM_Z * 100
    comx, comz = W(cxm, czm)
    for a_x, col, ls in ((0.0, S.TEXT2, (0, (3, 2))), (-a_brake, S.CRITICAL, "-")):
        px_ = (TG.COM_X + TG.COM_Z * (G * np.sin(th) - a_x) / (G * np.cos(th))) * 100   # tip_guard p_x
        lx, lz = W(np.array([cxm, px_]), np.array([czm, 0.0]))
        ax.plot(lx, lz, color=col, lw=PX(2.6), ls=ls, zorder=6)
        ax.scatter(lx[1:], lz[1:], s=PX(13) ** 2, color=col, edgecolor=S.PAPER, linewidth=PX(2), zorder=7)
    ax.scatter(comx, comz, s=PX(20) ** 2, color=S.TEXT, edgecolor=S.PAPER, linewidth=PX(2.5), zorder=8)
    # labels (all in text inks)
    tx = dict(fontsize=PX(FS["small"]), color=S.TEXT, linespacing=1.25)
    ax.annotate("centre of mass:\n3.05 cm behind\nthe axle,\n9.28 cm up", xy=(comx[0], comz[0]),
                xytext=(-18.6, 15.0), ha="left", va="center", zorder=9,
                arrowprops=dict(arrowstyle="-", color=S.TEXT2, lw=PX(1.4), shrinkA=4, shrinkB=6,
                                relpos=(1.0, 0.25)), **tx)
    kx, kz = W(-9.6, 0.0)
    ax.text(kx[0], kz[0] - 0.9, "rear caster", ha="right", va="top", rotation=-theta, rotation_mode="anchor", **tx)
    wx_, wz_ = W(0.0, 0.0)
    ax.annotate("wheel contact = front edge\n(there is no front caster)", xy=(wx_[0], wz_[0] - 0.3),
                xytext=(wx_[0] - 3.2, wz_[0] - 3.4), ha="left", va="top",
                arrowprops=dict(arrowstyle="-", color=S.TEXT2, lw=PX(1.4), shrinkA=2, shrinkB=0), **tx)
    dx, dz = W(np.array([6.5, 11.5]), np.array([1.2, 1.2]))
    ax.annotate("", xy=(dx[1], dz[1]), xytext=(dx[0], dz[0]),
                arrowprops=dict(arrowstyle="-|>", color=S.TEXT2, lw=PX(2), mutation_scale=PX(26)))
    ax.text(dx[0] + 0.2, dz[0] + 0.9, "downhill", ha="left", va="bottom", rotation=-theta, rotation_mode="anchor",
            **dict(tx, color=S.TEXT2))
    # key (inside the ground wedge)
    ky = -8.6
    for i, (col, ls, lab) in enumerate((
            (S.TEXT, "-", "support base: rear caster to wheel contact"),
            (S.TEXT2, (0, (3, 2)), "weight only: lands inside the base, stable"),
            (S.CRITICAL, "-", f"weight + braking {a_brake:.1f} m/s²: lands past the\nwheel contact, robot starts to tip forward"))):
        y = ky - 2.6 * i
        ax.plot([-18.3, -15.6], [y, y], color=col, lw=PX(7 if i == 0 else 2.6), ls=ls, solid_capstyle="butt")
        ax.text(-14.9, y + (0.75 if "\n" in lab else 0.0), lab, ha="left", va="top" if "\n" in lab else "center",
                **dict(tx, linespacing=1.15))
    ax.text(-18.6, 26.6, f"Side view on a {theta:.0f}° downhill, to scale", fontsize=PX(FS["title"]),
            fontweight="semibold", color=S.TEXT, ha="left", va="top")
    ax.set_xlim(-19, 14.5)
    ax.set_ylim(-17.4, 27)                         # bottom room so the key's last line clears the slot edge
    ax.set_aspect("equal")
    ax.axis("off")


def fig_tip():
    """Tip-over physics from tip_guard.py: schematic + largest safe braking vs downhill slope."""
    fig = plt.figure(figsize=(16.64, 7.2))
    ax0 = fig.add_axes([0.0, 0.0, 0.385, 1.0])
    _schematic(ax0)
    ax = fig.add_axes([0.475, 0.205, 0.505, 0.70])
    th = np.linspace(0, 20, 401)
    a0 = brake_limit(th)
    lo, hi = brake_limit(th, TG.COM_X + 0.005), brake_limit(th, TG.COM_X - 0.005)
    ag = np.array([guard_decel(t) for t in th])
    assert abs(guard_decel(15.0) - brake_limit(15.0, margin=TG.MARGIN)) < 1e-9     # code == formula
    ymax, a_abrupt = 4.4, 0.2 / TG.DT
    ax.fill_between(th, np.maximum(a0, 0), ymax, color=S.CRITICAL, alpha=0.07, lw=0, zorder=1)
    ax.fill_between(th, np.maximum(lo, 0), np.maximum(hi, 0), color=S.REF, alpha=0.28, lw=0, zorder=2,
                    label="tipping limit if the CoM sits ±5 mm off")
    ax.plot(th[a0 >= 0], a0[a0 >= 0], color=S.TEXT, lw=PX(3.2), zorder=4,
            label=f"tipping limit (CoM model), 0 at {tip_angle():.1f}°")
    ok = ag >= 0
    ax.plot(th[ok], ag[ok], color=S.GOOD, lw=PX(3.2), zorder=4,
            label=f"tip guard (3 mm margin), 0 at {tip_angle(margin=TG.MARGIN):.1f}°")
    ax.axhline(a_abrupt, color=S.TEXT, lw=PX(2.2), ls=(0, (5, 3)), zorder=3)
    ax.text(0.25, a_abrupt + 0.06, "abrupt stop command: 0.2 m/s to 0 in one 50 ms control tick = 4 m/s²",
            fontsize=PX(FS["small"]), color=S.TEXT, ha="left", va="bottom")
    ax.plot([15, 15], [0, 1.27], color=S.TEXT2, lw=PX(1.5), zorder=3)
    ax.text(15.0, 1.32, "course max 15°", fontsize=PX(FS["small"]), color=S.TEXT2, ha="center", va="bottom")
    for val, col, dx, dy, ha, va in ((brake_limit(15.0), S.TEXT, 0.3, 0.1, "left", "bottom"),
                                     (guard_decel(15.0), S.GOOD, -0.3, -0.07, "right", "top")):
        ax.scatter([15], [val], s=PX(14) ** 2, color=col, edgecolor=S.PAPER, linewidth=PX(2), zorder=6)
        ax.text(15 + dx, val + dy, f"{val:.2f}", fontsize=PX(FS["small"]), color=S.TEXT, ha=ha, va=va, zorder=7)
    for x_, col in ((tip_angle(), S.TEXT), (tip_angle(margin=TG.MARGIN), S.GOOD)):
        ax.scatter([x_], [0], s=PX(14) ** 2, color=col, edgecolor=S.PAPER, linewidth=PX(2), zorder=6, clip_on=False)
    ax.text(2.4, 3.62, "caster lifts: starts to tip", fontsize=PX(FS["legend"]), color=S.TEXT, ha="left",
            va="center")
    ax.text(0.5, 0.55, "stays on wheels + caster", fontsize=PX(FS["legend"]), color=S.TEXT, ha="left", va="center")
    leg = ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.885), frameon=False, fontsize=PX(FS["small"]),
                    handlelength=1.6, borderaxespad=0.2, labelspacing=0.45)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, ymax)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("downhill slope, nose down (deg)")
    ax.set_ylabel("braking deceleration (m/s²)")
    ax.set_title("Largest braking before the Burger tips forward", loc="left", pad=PX(14))
    S.clean_axes(ax, "y")
    note(fig, 0.475, 0.012, "Model: tip_guard.py, CoM from the MuJoCo model (not measured).\n"
         "MuJoCo slow-tilt re-run: standing robot tips at 18.0° (docs: 17.5°).",
         size=FS["small"], va="bottom", transform=fig.transFigure)
    rows = pd.DataFrame(dict(slope_deg=th, tip_limit_ms2=a0, tip_limit_com_fwd5mm=lo, tip_limit_com_back5mm=hi,
                             guard_allowed_ms2=ag))
    rows.iloc[::20].round(4).to_csv(S.DATA / "terrain_tip_model.csv", index=False)
    S.save(fig, "terrain_tip")


# ============================================================ 4b. MuJoCo stop test (re-run here)
def _mj_setup():
    """Plain MuJoCo (CPU) Burger from sim.py: burger.xml + base-plate spheres, PI wheel motors at
    their nominal parameters (MOTOR_NOMINAL, no latency). A uniform slope is made by tilting gravity."""
    import mujoco
    from tb3sim import sim as SIM                     # imports jax/mjx (prints a harmless warp message)
    m = SIM.build_model(world=None, underside=True)
    for a in ("left", "right"):                        # same switch as MjxBurger(motor="pi")
        m.actuator(a).gainprm[0] = 1.0
        m.actuator(a).biasprm[:] = 0.0
        m.actuator(a).ctrlrange[:] = [-2.0, 2.0]
    ids = dict(wl=m.joint("wheel_left").dofadr[0], wr=m.joint("wheel_right").dofadr[0],
               caster=m.geom("caster").id, base=m.body("base").id)
    return mujoco, SIM, m, ids


def _mj_run(env, slope_fn, v_fn, t_end, rec_from=0.0):
    """Generic 20 Hz loop. slope_fn(t) -> downhill slope (deg); v_fn(t, v_prev, grav_body) -> v command.
    Returns rows (t, slope, v_cmd, v_body, pitch_deg, caster_lift_mm); pitch > 0 = nose down vs the floor."""
    mujoco, SIM, m, ids = env
    prm = SIM.MOTOR_NOMINAL
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    n_sub = int(round(SIM.DT_CTRL / m.opt.timestep))
    h = m.opt.timestep
    integ = np.zeros(2)
    v_prev, rows = 0.0, []
    for k in range(int(round(t_end / SIM.DT_CTRL))):
        t = k * SIM.DT_CTRL
        th = np.radians(slope_fn(t))
        m.opt.gravity[:] = [G * np.sin(th), 0.0, -G * np.cos(th)]
        Rb = d.xmat[ids["base"]].reshape(3, 3)
        g_body = Rb.T @ (m.opt.gravity / G)            # what the IMU reads (unit gravity, robot frame)
        v_cmd = float(v_fn(t, v_prev, g_body))
        v_prev = v_cmd
        target = np.clip(np.full(2, v_cmd / SIM.WHEEL_R), -SIM.WHEEL_MAX, SIM.WHEEL_MAX)
        for _ in range(n_sub):                         # MjxBurger.step, motor "pi"
            wv = np.array([d.qvel[ids["wl"]], d.qvel[ids["wr"]]])
            err = target - wv
            integ = np.clip(integ + err * h, -prm["tau_stall"] / prm["ki"], prm["tau_stall"] / prm["ki"])
            tau = prm["kp"] * err + prm["ki"] * integ
            lim = prm["tau_stall"] * np.clip(1 - np.sign(tau) * wv / prm["w_noload"], 0.0, 1.0)
            d.ctrl[:] = np.clip(tau, -lim, lim)
            mujoco.mj_step(m, d)
        Rb = d.xmat[ids["base"]].reshape(3, 3)
        pitch = float(np.degrees(np.arctan2(-Rb[2, 0], Rb[0, 0])))
        lift = float(d.geom_xpos[ids["caster"]][2] - m.geom_size[ids["caster"], 0]) * 1000
        v_body = float(Rb[:, 0] @ d.qvel[:3])
        if t + SIM.DT_CTRL >= rec_from:
            rows.append((t + SIM.DT_CTRL, float(np.degrees(th)), v_cmd, v_body, pitch, lift))
    return np.array(rows)


T_STOP, T_AFTER, RAMP = 3.0, 2.0, 0.5                 # s, s, m/s^2 (gentle start)


def _stop_run(env, slope, v0, mode):
    """Drive downhill at v0, then at T_STOP command v = 0: 'abrupt' (no limiter) or through tip_guard.limit."""
    def v_fn(t, v_prev, g):
        if t < T_STOP:
            return min(v0, (t + 0.05) * RAMP)
        if mode == "abrupt":
            return 0.0
        return float(TG.limit(0.0, 0.0, v_prev, g)[0])
    return _mj_run(env, lambda t: slope, v_fn, T_STOP + T_AFTER)


def tip_sim_data(force=False):
    """Sweep (slope x speed x mode) + a quasi-static tilt ramp; cached in presentation/data."""
    f_sweep, f_static = S.DATA / "terrain_tip_sim.csv", S.DATA / "terrain_tip_static.csv"
    if f_sweep.exists() and f_static.exists() and not force:
        return pd.read_csv(f_sweep), pd.read_csv(f_static)
    env = _mj_setup()
    out = []
    for v0 in (0.10, 0.15, 0.20):
        for slope in np.arange(0.0, 17.01, 0.5):
            for mode in ("abrupt", "guard"):
                r = _stop_run(env, float(slope), v0, mode)
                after = r[r[:, 0] > T_STOP]
                tipped = bool((np.abs(after[:, 4]) > 35).any())       # sim.py: tilt > 35 deg = tipped
                first = after[0]
                out.append(dict(v0=v0, slope_deg=float(slope), mode=mode, tipped=tipped,
                                max_pitch_deg=float(after[:, 4].max()), max_caster_lift_mm=float(after[:, 5].max()),
                                v_before=float(r[r[:, 0] <= T_STOP][-1, 3]),
                                decel_first_tick=float((r[r[:, 0] <= T_STOP][-1, 3] - first[3]) / 0.05),
                                v_end=float(after[-1, 3]),
                                stop_time_s=float(after[np.argmax(np.abs(after[:, 3]) < 0.005), 0] - T_STOP)
                                if (np.abs(after[:, 3]) < 0.005).any() else np.nan))
    sweep = pd.DataFrame(out)
    # quasi-static: robot holds v = 0 while the slope rises 0.1 deg/s from 14 deg
    r = _mj_run(env, lambda t: 14.0 + 0.1 * max(0.0, t - 1.0), lambda t, vp, g: 0.0, 70.0)
    static = pd.DataFrame(r, columns=["t", "slope_deg", "v_cmd", "v_body", "pitch_deg", "caster_lift_mm"])
    sweep.round(4).to_csv(f_sweep, index=False)
    static.iloc[::10].round(4).to_csv(f_static, index=False)
    return sweep, static


def fig_tip_sim():
    """MuJoCo stop test re-run here: abrupt stop vs tip guard on uniform downhills."""
    sweep, static = tip_sim_data(force=True)
    env = _mj_setup()
    fig = plt.figure(figsize=(16.64, 7.2))
    ax = fig.add_axes([0.072, 0.205, 0.45, 0.66])
    ymax = 12.0
    speeds = [(0.20, S.TEXT, "o"), (0.15, S.TEXT2, "s"), (0.10, S.REF, "D")]
    first_flip = {}
    for v0, col, mk in speeds:
        d = sweep[(sweep.v0.round(2) == v0) & (sweep["mode"] == "abrupt")].sort_values("slope_deg")
        ok = d[~d.tipped]
        flip = d[d.tipped]
        last_ok = ok[ok.slope_deg < (flip.slope_deg.min() if len(flip) else 99)]
        ax.plot(last_ok.slope_deg, last_ok.max_pitch_deg, color=col, lw=PX(2.4), marker=mk, ms=PX(9),
                mec=S.PAPER, mew=PX(1.2), zorder=4, label=f"abrupt stop, {v0:.2f} m/s")
        if len(flip):
            x0 = float(flip.slope_deg.min())
            first_flip[v0] = x0
            assert flip.slope_deg.min() > ok.slope_deg.max()          # every steeper slope also flipped
            ax.plot([last_ok.slope_deg.iloc[-1], x0], [last_ok.max_pitch_deg.iloc[-1], ymax], color=col,
                    lw=PX(2.0), ls=(0, (2, 2)), zorder=3, clip_on=False)
            ax.scatter([x0], [ymax], marker="X", s=PX(20) ** 2, color=S.CRITICAL, edgecolor=S.PAPER,
                       linewidth=PX(1.5), zorder=6, clip_on=False)
    g = sweep[sweep["mode"] == "guard"].groupby("slope_deg").agg(max_pitch_deg=("max_pitch_deg", "max"),
                                                                tipped=("tipped", "any")).reset_index()
    assert not g.tipped.any()
    ax.plot(g.slope_deg, g.max_pitch_deg, color=S.GOOD, lw=PX(2.8), marker="o", ms=PX(9), mec=S.PAPER,
            mew=PX(1.2), zorder=5, label="through the tip guard, all 3 speeds")
    ax.text(17.15, 0.75, f"guard: max {g.max_pitch_deg.max():.1f}°,\nno flip to 17°",
            fontsize=PX(FS["small"]), color=S.TEXT, ha="right", va="bottom", linespacing=1.15)
    fl = ", ".join(f"{first_flip[v]:g}° ({v:.2f})" for v in sorted(first_flip, reverse=True))
    ax.text(0.2, ymax + 0.35, "flips (tilt > 35°) on every slope from " + fl, fontsize=PX(FS["small"]),
            color=S.TEXT, ha="left", va="bottom")
    ax.scatter([0.05], [ymax], marker="X", s=0, clip_on=False)
    ax.set_xlim(0, 17.2)
    ax.set_ylim(0, ymax)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel("downhill slope, nose down (deg)")
    ax.set_ylabel("max forward pitch after the stop (deg)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), frameon=False, fontsize=PX(FS["small"]),
              handlelength=1.8, labelspacing=0.4, borderaxespad=0.3)
    S.clean_axes(ax, "y")
    ax.set_title("Stop command while driving downhill", loc="left", pad=PX(50))

    # time traces at 15 deg, 0.2 m/s
    slope = 15.0
    tr = {m: _stop_run(env, slope, 0.2, m) for m in ("abrupt", "guard")}
    ax1 = fig.add_axes([0.635, 0.555, 0.345, 0.31])
    ax2 = fig.add_axes([0.635, 0.205, 0.345, 0.31], sharex=ax1)
    rows = []
    for mde, col, lab in (("abrupt", S.TEXT, "abrupt"), ("guard", S.GOOD, "tip guard")):
        r = tr[mde]
        t = r[:, 0] - T_STOP
        keep = t >= -0.5
        cut = np.argmax(r[:, 4] > 35) if (r[:, 4] > 35).any() else len(r)
        sel = keep & (np.arange(len(r)) <= cut)
        ax1.plot(t[sel], r[sel, 3], color=col, lw=PX(2.8), zorder=4, label=lab)
        ax2.plot(t[sel], np.minimum(r[sel, 4], 40), color=col, lw=PX(2.8), zorder=4)
        if cut < len(r):
            ax2.scatter([t[cut]], [min(r[cut, 4], 40)], marker="X", s=PX(20) ** 2, color=S.CRITICAL,
                        edgecolor=S.PAPER, linewidth=PX(1.5), zorder=6, clip_on=False)
            ax2.text(t[cut] + 0.08, 33, f"flipped {t[cut]:.2f} s\nafter the stop", fontsize=PX(FS["small"]),
                     color=S.TEXT, ha="left", va="top", linespacing=1.15)
        for i in np.where(sel)[0]:
            rows.append(dict(mode=mde, t_since_stop_s=round(float(t[i]), 3), v_cmd=r[i, 2], v_body=r[i, 3],
                             pitch_deg=r[i, 4], caster_lift_mm=r[i, 5]))
    for a_ in (ax1, ax2):
        a_.axvline(0, color=S.TEXT2, lw=PX(1.3), zorder=2)
        S.clean_axes(a_, "y")
    stop_g = sweep[(sweep.v0.round(2) == 0.2) & (sweep["mode"] == "guard") & (sweep.slope_deg == slope)]
    ax1.text(-0.05, 0.06, "stop\ncommand", fontsize=PX(FS["small"]), color=S.TEXT2, ha="right", va="bottom",
             linespacing=1.1)
    # |v| < 5 mm/s first reached when the guarded command hits 0; afterwards MuJoCo's soft contact lets the
    # parked robot creep ~6 mm/s downhill (also +5 mm/s while driving), so say "about 0", not "stopped"
    ax1.text(1.0, 0.03, f"≈ 0 after {float(stop_g.stop_time_s.iloc[0]):.2f} s", fontsize=PX(FS["small"]),
             color=S.TEXT, ha="left", va="bottom")
    ax1.text(0.52, 0.125, "tip guard", fontsize=PX(FS["small"]), color=S.TEXT, ha="left", va="bottom")
    ra = tr["abrupt"]
    ka = np.argmax(ra[:, 4] > 35)
    ax1.text(ra[ka, 0] - T_STOP + 0.03, 0.05, "abrupt", fontsize=PX(FS["small"]), color=S.TEXT, ha="left",
             va="top")
    pg = float(tr["guard"][:, 4][tr["guard"][:, 0] > T_STOP].max())          # 0.29 deg at 15 deg, 0.2 m/s
    ax2.text(0.45, 2.5, f"tip guard: pitch stays below {np.ceil(pg * 10) / 10:.1f}°", fontsize=PX(FS["small"]),
             color=S.TEXT, ha="left", va="bottom")
    ax1.set_ylim(-0.01, 0.23)
    ax1.set_yticks([0, 0.1, 0.2])
    ax1.set_ylabel("speed (m/s)")
    plt.setp(ax1.get_xticklabels(), visible=False)
    ax2.set_ylim(-2, 40)
    ax2.set_yticks([0, 10, 20, 30, 40])
    ax2.set_ylabel("pitch (deg)")
    ax2.set_xlim(-0.5, 2.0)
    ax2.set_xlabel("time since the stop command (s)")
    ax1.set_title(f"Traces at {slope:.0f}°, from 0.20 m/s", loc="left", pad=PX(12))
    fig.text(0.988, 0.985, "SIMULATED: MuJoCo, re-run for this presentation", fontsize=PX(FS["small"]),
             color=S.TEXT2, fontweight="semibold", ha="right", va="top")
    note(fig, 0.012, 0.012, "burger.xml + sim.py PI wheel motors at nominal values, no latency or randomisation; "
         "uniform slope via tilted gravity.\nDrive downhill, then at t = 0 command v = 0: directly (abrupt) or "
         "through tip_guard.limit every 50 ms.", size=FS["small"], va="bottom", transform=fig.transFigure)
    pd.DataFrame(rows).round(4).to_csv(S.DATA / "terrain_tip_sim_trace15.csv", index=False)
    S.save(fig, "terrain_tip_sim")


# ============================================================ 5. real robot: flat vs uneven floor
REAL_TRAJ = ["sine_slow", "spiral_slow", "star_slow"]
REAL_ROWS = ["lab8", "lab8_tuned", "pp", "pp_tuned", "rl_lab8", "rl_lab8_op", "rl_lab8_smo",
             "rl_pp", "rl_pp_op", "rl_pp_smo"]
MISFILED = ROOT / "runs/real/star_slow_lab8_20261209-202305.json"     # uneven run saved in runs/real
SUSPECT_FLAT = {"sine_slow_lab8_20261208-153502", "sine_slow_lab8_20261208-153617",
                "sine_slow_lab8_20261208-153730"}                       # logged 3 min before a deleted uneven batch


def _row_key(meta):
    """Pair flat and uneven runs by (family, variant): rl_lab8_v3 == rl_lab8_op, v4 == smo (same files)."""
    fam, var = meta["family"], meta["variant"]
    base = {"lab8": "lab8", "pp": "pp", "rl_lab8": "rl_lab8", "rl_pp": "rl_pp"}[fam]
    return base + {"base": "", "tuned": "_tuned", "handset": "", "op": "_op", "smo": "_smo"}.get(var, "_" + var)


def real_runs():
    """Every slow-path real-robot run on the flat floor (runs/slower_real) and the uneven floor
    (runs/slow_uneven + one misfiled run), with the RMS recomputed from the CSV log."""
    files = [("flat", f) for f in sorted((ROOT / "runs/slower_real").glob("*.json"))]
    files += [("uneven", f) for f in sorted((ROOT / "runs/slow_uneven").glob("*.json"))] + [("uneven", MISFILED)]
    rows = []
    for floor, js in files:
        j = json.loads(js.read_text())
        if j.get("trajectory") not in REAL_TRAJ:
            continue
        when = S.parse_run_time(js.stem)
        meta = S.controller_meta(j["controller"], when)
        if meta["variant"] == "v1":                     # Nov 24 policies: never run on the uneven floor
            continue
        df = S.load_run(js.with_suffix(".csv"))
        err = df.err_cm[df.t <= j["ref_duration_s"] + 1e-9]
        r = S.rms(err)
        assert abs(r - j["offset_point_rms_err_cm"]) < 0.02, (js, r, j["offset_point_rms_err_cm"])
        rows.append(dict(floor=floor, run=js.stem, folder=js.parent.name, trajectory=j["trajectory"],
                         controller=j["controller"], row=_row_key(meta), variant=meta["variant"],
                         label=meta["label"], when=when, rms_cm=r, end_reason=j.get("end_reason"),
                         max_abs_pitch_deg=j.get("max_abs_pitch_deg"), max_abs_roll_deg=j.get("max_abs_roll_deg"),
                         min_tip_margin_mm=j.get("min_tip_margin_mm"), imu_msgs=j.get("imu_msgs"),
                         flag=("misfiled in runs/real" if js == MISFILED else
                               "floor uncertain" if js.stem in SUSPECT_FLAT else "")))
    return pd.DataFrame(rows)


def fig_real_uneven():
    d = real_runs()
    d.assign(when=d.when.astype(str)).round(4).to_csv(S.DATA / "terrain_real_uneven_runs.csv", index=False)
    use = d[d.flag != "floor uncertain"]
    cells = []
    for (row, traj), g in use.groupby(["row", "trajectory"]):
        f, u = g[g.floor == "flat"].rms_cm, g[g.floor == "uneven"].rms_cm
        cells.append(dict(row=row, trajectory=traj, n_flat=len(f), n_uneven=len(u), flat_median=f.median(),
                          uneven_median=u.median(), ratio=u.median() / f.median()))
    cells = pd.DataFrame(cells)
    assert len(cells) == 30 and (cells.n_flat > 0).all() and (cells.n_uneven > 0).all()
    cells.round(4).to_csv(S.DATA / "terrain_real_uneven.csv", index=False)

    fig = plt.figure(figsize=(16.64, 7.2))
    x0, x1, gap, bot, top = 0.262, 0.985, 0.016, 0.205, 0.855
    pw = (x1 - x0 - 2 * gap) / 3
    axes = [fig.add_axes([x0 + i * (pw + gap), bot, pw, top - bot]) for i in range(3)]
    ypos = {r: i for i, r in enumerate(REAL_ROWS)}
    for ax, traj in zip(axes, REAL_TRAJ):
        for r in REAL_ROWS:
            y = ypos[r]
            g = d[(d.row == r) & (d.trajectory == traj)]
            c = cells[(cells.row == r) & (cells.trajectory == traj)].iloc[0]
            ax.plot([c.flat_median, c.uneven_median], [y, y], color=S.AXIS, lw=PX(3), zorder=1,
                    solid_capstyle="round")
            for _, q in g.iterrows():
                meta = S.controller_meta(q.controller, q.when)
                if q.floor == "flat":
                    hollow = q.flag == "floor uncertain"
                    ax.scatter([q.rms_cm], [y - 0.16], marker=meta["marker"], s=PX(15) ** 2,
                               facecolor=S.PAPER if hollow else S.REF, edgecolor=S.REF if hollow else S.PAPER,
                               linewidth=PX(2.2 if hollow else 1.5), zorder=3)
                else:
                    S.mark(ax, [q.rms_cm], [y + 0.16], meta, size_px=17)
        ax.set_xscale("log")
        ax.set_xlim(0.45, 110)
        ax.set_xticks([1, 3, 10, 30, 100])
        ax.set_xticklabels(["1", "3", "10", "30", "100"])
        ax.minorticks_off()
        ax.set_ylim(len(REAL_ROWS) - 0.45, -0.6)
        ax.set_yticks(range(len(REAL_ROWS)))
        ax.set_yticklabels([] if ax is not axes[0] else
                           [S.controller_meta(r, S.RETRAIN_CUTOFF)["label"] for r in REAL_ROWS],
                           fontsize=PX(FS["small"]))
        ax.tick_params(axis="y", length=0)
        S.clean_axes(ax, "x")
        for yb in (1.5, 3.5, 6.5):
            ax.axhline(yb, color=S.GRID, lw=PX(2), zorder=0)
        ax.set_title(traj.replace("_slow", " (slow)"), loc="left", fontsize=PX(FS["label"]), pad=PX(8))
    axes[1].set_xlabel("RMS error of the 0.10 m point (cm, log scale, wheel odometry)")
    hs = [Line2D([], [], ls="", marker="o", ms=PX(15), mfc=S.REF, mec=S.PAPER, label="flat floor (runs/slower_real)"),
          Line2D([], [], ls="", marker="o", ms=PX(15), mfc=S.TEXT2, mec=S.PAPER,
                 label="uneven floor (runs/slow_uneven), colour = controller"),
          Line2D([], [], color=S.AXIS, lw=PX(3), label="medians")]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.005, 0.995), ncol=3, frameon=False,
               fontsize=PX(FS["small"]), handletextpad=0.4, columnspacing=1.4)
    n_up = int((cells.uneven_median > cells.flat_median).sum())
    from scipy.stats import binomtest
    p_sign = binomtest(n_up, len(cells), 0.5).pvalue                   # two-sided sign test over the 30 cells
    note(fig, 0.005, 0.012,
         f"1-3 runs per floor. Uneven median > flat median in {n_up} of 30 cells (median ratio "
         f"{cells.ratio.median():.2f}; sign test p = {p_sign:.2f}). Flat: Dec 8-9 afternoons; uneven: Dec 9 evening.\n"
         "Star Lab 8 uneven run was filed in runs/real. Hollow grey circles = 3 Lab 8 sine runs (Dec 8 15:35) of unclear floor, "
         "not in the median.", size=FS["small"], va="bottom", transform=fig.transFigure)
    # policies/rl_*_op|smo.npz are byte-identical renames of rl_*_v3|v4.npz (git blobs, 55e8085 vs 338e6a2);
    # rl_lab8.npz / rl_pp.npz last changed Dec 9 12:34, before every Dec 9 run
    note(fig, 0.985, 0.995, "RL rows: same policy file on both floors\n(op / smo = v3 / v4, renamed Dec 9)",
         size=FS["small"], ha="right", va="top", transform=fig.transFigure)
    S.save(fig, "terrain_real_uneven")


# ============================================================ 6. IMU on the real robot
CONTACTS = np.array([[0.0, TG.B], [0.0, -TG.B], [TG.CASTER_X, 0.0]])   # left wheel, right wheel, caster (m)


def predicted_course_tilt(df, traj, c):
    """Pitch / roll (deg) the Burger would have had if this logged path (odometry) had been driven on the
    printed course2 from its recorded start pose: rigid 3-point contact on the 5 mm height map."""
    s = c["starts"][traj.replace("_slow", "")]
    X = s[0] + np.cos(s[2]) * df.x.values - np.sin(s[2]) * df.y.values
    Y = s[1] + np.sin(s[2]) * df.x.values + np.cos(s[2]) * df.y.values
    TH = s[2] + df.theta.values
    pts = np.stack([np.stack([X + np.cos(TH) * cx - np.sin(TH) * cy, Y + np.sin(TH) * cx + np.cos(TH) * cy], -1)
                    for cx, cy in CONTACTS], 1)
    z = T.height_at((c["h"], c["res"], 0.0, 0.0), pts)
    pitch = np.degrees(np.arctan2(z[:, 2] - 0.5 * (z[:, 0] + z[:, 1]), -TG.CASTER_X))   # + = nose down
    roll = np.degrees(np.arctan2(z[:, 0] - z[:, 1], 2 * TG.B))                          # + = left side up
    return pitch, roll


def imu_rows(df):
    """Rows logged after the first IMU message (before it, track.py logs the flat default: g = (0, 0, -1),
    pitch = roll = 0, which would read as a fake 2-4 deg tilt change against the IMU's own offset)."""
    return df[~((df.g_fwd == 0) & (df.g_left == 0))]


def imu_runs():
    """Per-run IMU statistics (runs with IMU columns) + what course2 would have produced."""
    c = load_course("course2")
    d = real_runs()
    out = []
    for _, q in d.iterrows():
        if q.flag == "floor uncertain":
            continue
        csv = ROOT / "runs" / q.folder / (q.run + ".csv")
        df = S.load_run(csv)
        if "pitch_deg" not in df or df.pitch_deg.isna().all():
            continue
        df = imu_rows(df)
        rest = df[df.t <= 1.0]           # first second: robot starting off on flat floor (not at rest)
        dp, dr = df.pitch_deg - rest.pitch_deg.median(), df.roll_deg - rest.roll_deg.median()
        row = dict(floor=q.floor, run=q.run, trajectory=q.trajectory, controller=q.controller,
                   standing_pitch_deg=df.pitch_deg.iloc[:3].median(),
                   rest_pitch_deg=rest.pitch_deg.median(), rest_roll_deg=rest.roll_deg.median(),
                   max_abs_pitch_deg=df.pitch_deg.abs().max(), max_abs_roll_deg=df.roll_deg.abs().max(),
                   max_pitch_change_deg=dp.abs().max(), max_roll_change_deg=dr.abs().max(),
                   min_tip_margin_mm=df.tip_margin_mm.min())
        if q.floor == "uneven":
            pp, pr = predicted_course_tilt(df, q.trajectory, c)
            row.update(course2_max_pitch_deg=np.abs(pp).max(), course2_max_roll_deg=np.abs(pr).max(),
                       corr_pitch=np.corrcoef(pp, dp)[0, 1], corr_roll=np.corrcoef(pr, dr)[0, 1])
        out.append(row)
    return pd.DataFrame(out)


UNEVEN_RUN = ROOT / "runs/slow_uneven/sine_slow_lab8_20261209-172318.csv"
FLAT_RUN = ROOT / "runs/slower_real/sine_slow_lab8_20261209-135311.csv"


def fig_imu_trace():
    """One real run on the uneven floor vs its flat-floor twin: IMU tilt, tip margin, tracking error."""
    c = load_course("course2")
    runs = {}
    for key, path in (("flat", FLAT_RUN), ("uneven", UNEVEN_RUN)):
        df = S.load_run(path)
        j = json.loads(path.with_suffix(".json").read_text())
        df = df[df.t <= j["ref_duration_s"] + 1e-9].copy()
        ok = df.index.isin(imu_rows(df).index)                 # (both example runs have IMU from t = 0)
        rest = df[ok & (df.t <= 1.0)]
        df["dpitch"] = np.where(ok, df.pitch_deg - rest.pitch_deg.median(), np.nan)
        df["droll"] = np.where(ok, df.roll_deg - rest.roll_deg.median(), np.nan)
        runs[key] = (df, j)
    du = runs["uneven"][0]
    pp, pr = predicted_course_tilt(du, "sine_slow", c)
    fig = plt.figure(figsize=(16.64, 7.2))
    L, R, B, Tp, gx, gy = 0.075, 0.985, 0.2, 0.84, 0.085, 0.075
    w, h = (R - L - gx) / 2, (Tp - B - gy) / 2
    axs = {k: fig.add_axes([L + (w + gx) * i, B + (h + gy) * (1 - jy), w, h])
           for k, (i, jy) in dict(pitch=(0, 0), roll=(1, 0), margin=(0, 1), err=(1, 1)).items()}
    fl, un = runs["flat"], runs["uneven"]
    kw_f = dict(color=S.REF, lw=PX(2.4), zorder=3)
    kw_u = dict(color=S.BLUE, lw=PX(2.4), zorder=4)
    kw_p = dict(color=S.TEXT, lw=PX(2.0), ls=(0, (4, 2.5)), zorder=2)
    axs["pitch"].plot(du.t, pp, **kw_p)
    axs["roll"].plot(du.t, pr, **kw_p)
    for df, kw in ((fl[0], kw_f), (un[0], kw_u)):
        axs["pitch"].plot(df.t, df.dpitch, **kw)
        axs["roll"].plot(df.t, df.droll, **kw)
        axs["margin"].plot(df.t, df.tip_margin_mm, **kw)
        axs["err"].plot(df.t, df.err_cm, **kw)
    lvl = 1000 * TG.margin(np.array([0.0, 0.0, -1.0]))
    for y, lab in ((lvl, f"level ground (model): {lvl:.1f} mm"), (5.0, "track.py warns below 5 mm")):
        axs["margin"].axhline(y, color=S.TEXT2, lw=PX(1.3), ls=(0, (2, 2)), zorder=1)
        axs["margin"].text(0.3, y + (-4.0 if y > 10 else 1.0), lab, fontsize=PX(FS["small"]), color=S.TEXT2,
                           ha="left", va="top" if y > 10 else "bottom")
    axs["pitch"].set_ylabel("pitch (deg)")
    axs["roll"].set_ylabel("roll (deg)")
    axs["margin"].set_ylabel("tip margin (mm)")
    axs["err"].set_ylabel("error (cm)")
    axs["pitch"].set_ylim(-8, 16)
    axs["roll"].set_ylim(-16, 16)
    axs["margin"].set_ylim(0, 38)
    axs["err"].set_ylim(0, 4)
    titles = dict(pitch="Pitch change from the start, + = nose down",
                  roll="Roll change from the start, + = left side up",
                  margin="Static tip margin from the IMU", err="Tracking error of the 0.10 m point")
    for k, ax in axs.items():
        ax.set_xlim(0, 27.6)
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        S.clean_axes(ax, "y")
        ax.set_title(titles[k], loc="left", fontsize=PX(FS["legend"]), pad=PX(6))
        if k in ("pitch", "roll"):
            plt.setp(ax.get_xticklabels(), visible=False)
        else:
            ax.set_xlabel("time (s)")
    hs = [Line2D([], [], **kw_f, label=f"flat floor, Dec 9 13:53 (RMS {fl[1]['offset_point_rms_err_cm']:.2f} cm)"),
          Line2D([], [], **kw_u, label=f"uneven floor, Dec 9 17:23 (RMS {un[1]['offset_point_rms_err_cm']:.2f} cm)"),
          Line2D([], [], **kw_p, label="predicted if the floor were course2")]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.005, 0.995), ncol=3, frameon=False,
               fontsize=PX(FS["small"]), handlelength=2.0, columnspacing=1.6)
    note(fig, 0.005, 0.012, "Real robot, Lab 8, sine (slow). Tilt = IMU orientation minus its median over the first "
         "second (the IMU reads about -2° pitch standing, -3° while\nspeeding up; accelerations move it). Course2 "
         "prediction: wheels + caster on the 5 mm height map along this run's odometry, from course2's sine start.",
         size=FS["small"], va="bottom", transform=fig.transFigure)
    pd.DataFrame(dict(t=du.t.values, uneven_dpitch=du.dpitch.values, uneven_droll=du.droll.values,
                      course2_pitch=pp, course2_roll=pr, uneven_tip_margin_mm=du.tip_margin_mm.values,
                      uneven_err_cm=du.err_cm.values)).round(4).to_csv(S.DATA / "terrain_imu_trace.csv", index=False)
    S.save(fig, "terrain_imu_trace")


def fig_imu_stats():
    """Every real slow run with IMU data: tilt and tip margin, flat vs uneven vs course2 prediction."""
    d = imu_runs()
    d.round(4).to_csv(S.DATA / "terrain_imu_runs.csv", index=False)
    fl, un = d[d.floor == "flat"], d[d.floor == "uneven"]
    panels = [("max_pitch_change_deg", "course2_max_pitch_deg", "Largest pitch change (deg)", (0, 16)),
              ("max_roll_change_deg", "course2_max_roll_deg", "Largest roll change (deg)", (0, 16)),
              ("min_tip_margin_mm", None, "Smallest tip margin (mm)", (0, 35))]
    fig = plt.figure(figsize=(16.64, 6.0))
    L, R, B, Tp, gx = 0.06, 0.99, 0.27, 0.88, 0.07
    w = (R - L - 2 * gx) / 3
    rng = np.random.default_rng(0)
    for i, (col, pcol, title, ylim) in enumerate(panels):
        ax = fig.add_axes([L + i * (w + gx), B, w, Tp - B])
        groups = [("flat floor", fl[col], S.REF, True), ("uneven floor", un[col], S.TEXT2, True)]
        if pcol:
            groups.append(("course2,", un[pcol], S.TEXT, False))
        for k, (lab, v, colr, filled) in enumerate(groups):
            x = k + rng.uniform(-0.17, 0.17, len(v))
            ax.scatter(x, v, s=PX(13) ** 2, facecolor=colr if filled else S.PAPER, edgecolor=S.PAPER if filled else colr,
                       linewidth=PX(1.5 if filled else 2.0), zorder=3)
            med = float(np.median(v))
            ax.plot([k - 0.3, k + 0.3], [med, med], color=S.TEXT, lw=PX(3), zorder=4)
            ax.text(k + 0.33, med, f"{med:.1f}", fontsize=PX(FS["small"]), color=S.TEXT, ha="left", va="center")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] + ("\npredicted" if g[0] == "course2," else f"\n{len(g[1])} runs") for g in groups],
                           fontsize=PX(FS["small"]))
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.55, len(groups) - 0.35)
        ax.set_ylim(*ylim)
        S.clean_axes(ax, "y")
        ax.set_title(title, loc="left", fontsize=PX(FS["label"]), pad=PX(8))
        if col == "min_tip_margin_mm":
            ax.axhline(5, color=S.TEXT2, lw=PX(1.3), ls=(0, (2, 2)))
            ax.text(1.6, 5.6, "warning\n5 mm", fontsize=PX(FS["small"]), color=S.TEXT2, ha="right", va="bottom",
                    linespacing=1.1)
    n_rl = int(fl.controller.str.startswith("rl").sum())
    assert set(fl.controller[~fl.controller.str.startswith("rl")]) == {"lab8"}
    note(fig, 0.005, 0.012, "Real robot, slow sine / spiral / star runs with IMU logging. Flat: Dec 9 afternoon "
         f"({len(fl) - n_rl} Lab 8 + {n_rl} RL runs); uneven: Dec 9 evening (all {un.controller.nunique()} "
         "controllers).\nBar = median. Tilt relative to each run's first second. Course2 (predicted): the same "
         f"{len(un)} uneven-floor odometry paths laid on course2 from its start poses.",
         size=FS["small"], va="bottom", transform=fig.transFigure)
    S.save(fig, "terrain_imu_stats")


# ============================================================ 7. shortened-run terrain table (SYSTEM_SUMMARY)
SMOKE_COLS = ["30 mm", "60 mm", "15 deg", "course", "flat"]


def smoke_table(raw=False):
    """Parse the 'Shortened-run results (not conclusions)' table of SYSTEM_SUMMARY.md.
    raw=True keeps the cells as written there (e.g. '3.10', '4.0'), for printing."""
    txt = (ROOT / "SYSTEM_SUMMARY.md").read_text().splitlines()
    i0 = next(i for i, l in enumerate(txt) if l.startswith("| controller | 30 mm"))
    rows = []
    for line in txt[i0 + 2:]:
        if not line.startswith("|"):
            break
        cells = [c.strip().replace("**", "") for c in line.strip("|").split("|")]
        name, vals = cells[0], cells[1:]
        if " / " in vals[0]:
            names = name.split(" / ")
            suffix = ""
            if " (" in names[-1]:
                names[-1], suffix = names[-1].split(" (", 1)
                suffix = " (" + suffix
            for k, nm in enumerate(names):
                rows.append([nm + suffix] + [v.split(" / ")[k].strip() for v in vals])
        else:
            rows.append([name.replace(" / ", " = ")] + [v.strip() for v in vals])
    t = pd.DataFrame(rows, columns=["controller"] + SMOKE_COLS)
    if not raw:
        t[SMOKE_COLS] = t[SMOKE_COLS].astype(float)
    return t


SMOKE_FAMILY = [("lab8", "lab8"), ("lab8_int", "lab8"), ("pp_terrain", "pp"), ("pp_imu", "pp"), ("pp", "pp"),
                ("rl_lab8", "rl_lab8"), ("rl_pp", "rl_pp"), ("rl ", "rl")]


def fig_smoke_table():
    t = smoke_table()
    t.to_csv(S.DATA / "terrain_smoke_table.csv", index=False)
    shown = smoke_table(raw=True)[SMOKE_COLS].values          # cell text exactly as in SYSTEM_SUMMARY.md
    fam = [next(f for p_, f in SMOKE_FAMILY if r.startswith(p_)) for r in t.controller]
    v = t[SMOKE_COLS].values
    fig = plt.figure(figsize=(16.64, 7.2))
    ax = fig.add_axes([0.335, 0.115, 0.455, 0.66])
    norm = LogNorm(0.05, 70)
    im = ax.imshow(v, cmap=SEQ, norm=norm, aspect="auto")
    for (i, j), val in np.ndenumerate(v):
        rgb = np.array(SEQ(norm(val))[:3])
        dark = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) < 0.45
        ax.text(j, i, shown[i, j], ha="center", va="center", fontsize=PX(FS["small"]),
                color="white" if dark else S.TEXT)
    for yb in (4.5, 7.5):
        ax.axhline(yb, color=S.PAPER, lw=PX(6))
    ax.set_xticks(range(len(SMOKE_COLS)))
    ax.set_xticklabels(["30 mm\npatches", "60 mm\npatches", "15° steep\npatches", "printed\ncourse", "flat\nfloor"],
                       fontsize=PX(FS["small"]))
    ax.xaxis.tick_top()
    ax.grid(False)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="y", pad=PX(24))
    labels = [r.replace("lab8_int_terrain = lab8_imu_terrain", "lab8_int_terrain = lab8_imu_terrain")
              for r in t.controller]
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(labels, fontsize=PX(FS["small"]))
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i, f in enumerate(fam):                       # family colour keys left of the labels
        ax.add_patch(plt.Rectangle((-0.5 - 0.12, i - 0.32), 0.07, 0.64, color=S.FAMILIES[f]["color"],
                                   transform=ax.transData, clip_on=False))
    ax.set_xlim(-0.5, len(SMOKE_COLS) - 0.5)
    grp = [(2.0, "classical"), (6.0, "RL, flat-trained"), (9.0, "RL, terrain + IMU")]
    for y, lab in grp:
        ax.text(len(SMOKE_COLS) - 0.4, y, lab, fontsize=PX(FS["small"]), color=S.TEXT2, ha="left", va="center")
    cax = fig.add_axes([0.925, 0.115, 0.016, 0.66])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0.1, 0.3, 1, 3, 10, 30])
    cb.set_ticklabels(["0.1", "0.3", "1", "3", "10", "30"])
    cb.ax.tick_params(labelsize=PX(FS["small"]), length=0)
    cb.outline.set_visible(False)
    cb.set_label("RMS error (cm, log colour)", fontsize=PX(FS["small"]), color=S.TEXT2)
    fig.text(0.005, 0.985, "Shortened runs (smoke), not conclusions", fontsize=PX(FS["title"]), fontweight="semibold",
             color=S.TEXT, ha="left", va="top")
    fig.text(0.005, 0.925, "MuJoCo terrain benchmark, RMS (cm): 32 tuning trials, 15M RL steps, 2 placements per "
             "condition (table in SYSTEM_SUMMARY.md, written Dec 5)", fontsize=PX(FS["small"]), color=S.TEXT2,
             ha="left", va="top")
    note(fig, 0.005, 0.012, "Flat-trained rl_lab8 / rl_pp = the Nov 24 policies; terrain RL rows = 15M-step smoke "
         "runs, not the 50M-step v5 policies.\nNo run tipped, scraped or lifted its caster.", size=FS["small"],
         va="bottom", transform=fig.transFigure)
    S.save(fig, "terrain_smoke_table")


# ============================================================ 8. simulation worlds (training / held-out test)
def _shaded(h_mm, res, vmax=100.0, exag=8.0):
    """Sequential colour by height, lightly multiplied by a hillshade (keeps the hue)."""
    from matplotlib.colors import LightSource
    shade = LightSource(azdeg=315, altdeg=40).hillshade(h_mm / 1000.0, vert_exag=exag, dx=res, dy=res)
    rgb = SEQ(np.clip(h_mm / vmax, 0, 1))[..., :3]
    return rgb * (0.82 + 0.18 * shade[..., None])


def fig_worlds():
    """The MuJoCo training world (seed 0) and the held-out benchmark world, same colour scale (~65 s)."""
    wtr = T.make_world(0)                                   # train_rl.py / tune_gains.py
    c = load_course("course2")
    wte = T.make_test_world(c["h"], seed=1)                 # benchmark_terrain.py
    W_, H_ = 1664.0, 720.0
    Hpx = 515.0                                             # px for 19 m: same metres-per-pixel in both maps
    m2px = Hpx / 19.0
    L, B, gap = 92.0, 148.0, 100.0
    ax1 = fig_ax = None
    fig = plt.figure(figsize=(W_ / 100, H_ / 100))
    ax1 = fig.add_axes([L / W_, B / H_, 19.0 * m2px / W_, 19.0 * m2px / H_])
    ax2 = fig.add_axes([(L + 19.0 * m2px + gap) / W_, B / H_, 27.0 * m2px / W_, 13.5 * m2px / H_])
    rows = []
    for ax, w, name in ((ax1, wtr, "training"), (ax2, wte, "test")):
        ext = [w.x0 - w.res / 2, w.x0 + (w.h.shape[1] - 0.5) * w.res, w.y0 - w.res / 2, w.y0 + (w.h.shape[0] - 0.5) * w.res]
        ax.imshow(_shaded(w.h * 1000, w.res), origin="lower", extent=ext, interpolation="bilinear")
        ax.set_aspect("equal")
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.tick_params(labelsize=PX(FS["small"]))
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_color(S.AXIS)
        for q in w.patches:
            inf = q.get("info", {})
            rows.append(dict(world=name, x=q["x"], y=q["y"], group=q.get("group", f"peak {q['peak'] * 1000:.0f} mm"),
                             peak_mm=1000 * inf.get("peak", q["peak"]), max_slope_deg=inf.get("max_slope_deg", np.nan),
                             max_curvature=inf.get("max_curvature", np.nan)))
    pt_ = pd.DataFrame(rows)
    pt_.round(4).to_csv(S.DATA / "terrain_worlds_patches.csv", index=False)
    tr = pt_[pt_.world == "training"]                       # patch (x, y) = lower-left corner, 2.5 m square
    for x, g in tr.groupby("x"):
        lo, hi = g.max_slope_deg.min(), g.max_slope_deg.max()
        sl = "15° steep" if lo > 14.9 else (f"{lo:.0f}°" if round(lo) == round(hi) else f"{lo:.0f}-{hi:.0f}°")
        ax1.text(x + 1.25, g.y.max() + 2.5 + 0.3, f"{g.peak_mm.max():.0f} mm\n{sl}", fontsize=PX(FS["small"]),
                 color=S.TEXT, ha="center", va="bottom", linespacing=1.1)
    te = pt_[pt_.world == "test"]
    top2 = wte.y0 + (wte.h.shape[0] - 0.5) * wte.res        # labels in one row just above this map (no room inside)
    hdr = dict(fontsize=PX(FS["small"]), color=S.TEXT, ha="center", va="bottom", linespacing=1.1, clip_on=False)
    for grp, g in te.groupby("group", sort=False):
        q = g.iloc[0]
        if grp == "course":
            ax2.text(q.x + 1.25, top2 + 0.25, "printed\ncourse2", **hdr)
        elif grp == "flat":
            ax2.add_patch(plt.Rectangle((q.x, q.y), 5.0, 5.0, fill=False, ec=S.TEXT2, lw=PX(1.5), ls=(0, (3, 2))))
            ax2.text(q.x + 2.5, top2 + 0.25, "flat\nzone", **hdr)
        else:
            lo, hi = g.max_slope_deg.min(), g.max_slope_deg.max()
            sl = "15° steep" if lo > 14.9 else f"{lo:.0f}-{hi:.0f}°"
            p0, p1 = g.peak_mm.min(), g.peak_mm.max()
            pk = f"{p1:.0f} mm" if round(p0) == round(p1) else f"{p0:.0f}-{p1:.0f} mm"
            dx = 0.35 if round(p0) != round(p1) else 0.0      # a wide "90-95 mm" label would touch "60 mm"
            ax2.text(q.x + 1.25 + dx, top2 + 0.25, f"{pk}\n{sl}", **hdr)
    ax1.set_title(f"Training world (seed 0): {wtr.size[0]:.0f} × {wtr.size[1]:.0f} m", loc="left",
                  fontsize=PX(FS["label"]), pad=PX(10))
    ax2.set_title(f"Held-out benchmark world (seed 1): {wte.size[0]:.0f} × {wte.size[1]:.1f} m", loc="left",
                  fontsize=PX(FS["label"]), pad=PX(92))
    for ax in (ax1, ax2):
        ax.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax2.set_ylabel("y (m)")
    pos = ax2.get_position()
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 100))
    cax = fig.add_axes([pos.x1 + 0.018, pos.y0, 0.012, pos.height])
    cb = fig.colorbar(sm, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=PX(FS["small"]), length=0)
    cb.set_ticks([0, 20, 40, 60, 80, 100])
    cb.set_label("height (mm), lightly hill-shaded", fontsize=PX(FS["small"]), color=S.TEXT2)
    note(fig, 0.005, 0.012, "Generated here with sim/tb3sim/terrain.py on the 2 cm simulation grid (same scale in both "
         "maps). Patches 2.5 m with 1 m flat corridors; every bump\nhas at most 15° slope and 2 /m curvature. RL "
         "training and gain tuning use the training world; benchmark_terrain.py uses the held-out one.",
         size=FS["small"], va="bottom", transform=fig.transFigure)
    S.save(fig, "terrain_worlds")


# ============================================================ main
FIGURES = {
    "course": fig_course,
    "course_paths": fig_course_paths,
    "slope": fig_slope,
    "3d": fig_3d,
    "tip": fig_tip,
    "tip_sim": fig_tip_sim,
    "real_uneven": fig_real_uneven,
    "imu_trace": fig_imu_trace,
    "imu_stats": fig_imu_stats,
    "smoke_table": fig_smoke_table,
    "worlds": fig_worlds,
}


def main(argv):
    names = argv or list(FIGURES)
    for n in names:
        FIGURES[n]()
        print("done", n, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
