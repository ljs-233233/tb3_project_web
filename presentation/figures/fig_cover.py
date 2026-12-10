"""Cover art: the figure-eight reference and the path the real robot's centre drove under Lab 8.

    python3 presentation/figures/fig_cover.py            # both versions
    python3 presentation/figures/fig_cover.py on_dark    # one (names: see FIGURES at the bottom)

The same drawing as the inline SVG on the deck's cover slide (560 x 560 slide px), redrawn here
with a transparent background and saved at 4x:
  * deck_cover_eight_on_dark.png  - the cover's own colours, for dark backgrounds (on #13151F it
    looks exactly like the cover);
  * deck_cover_eight_on_light.png - the same geometry in the light-slide ink, for light backgrounds.
Inside the robot ring nothing is drawn (the cover hid the paths there with a dark fill).

Data: runs/slower_real/eight_lab8_20261208-131147.csv (real robot, slow eight, Lab 8, wheel odometry),
t <= 24.25 s. Reference = (x_d, y_d); robot = (x, y), the axle centre; the white dot is the tracked
point 0.10 m ahead of the centre, at t = 7.5 s.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

RUN = S.ROOT / "runs/slower_real/eight_lab8_20261208-131147.csv"
T_END, T_MARK = 24.25, 7.5          # end of the reference; time of the robot marker
W = 560                             # canvas, slide px (the cover's SVG viewBox)
M = 24 * W / 620                    # margin: the cover's 620-px design scaled to 560
R_RING, R_DOT = 18, 7               # robot ring and tracked-point dot radii, px

STYLES = {   # band = reference, path = robot centre, ink = centre-to-point line and dot
    "on_dark": dict(band="#EEF0F6", band_alpha=0.38, path="#A99BFF", ring="#A99BFF", ink="#EEF0F6"),
    "on_light": dict(band="#1C1F2A", band_alpha=0.22, path="#5B47E0", ring="#5B47E0", ink="#1C1F2A"),
}


def geometry():
    """Canvas coordinates (y down), exactly as the cover's SVG was built (every 2nd sample)."""
    df = S.load_run(RUN)
    act = df[df.t <= T_END]
    X, Y = np.r_[act.x_d, act.x], np.r_[act.y_d, act.y]
    x0, x1, y0, y1 = X.min(), X.max(), Y.min(), Y.max()
    s = (W - 2 * M) / max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    def P(x, y):
        return W / 2 + (np.asarray(x) - cx) * s, W / 2 - (np.asarray(y) - cy) * s

    ref = P(act.x_d.values[::2], act.y_d.values[::2])
    rob = P(act.x.values[::2], act.y.values[::2])
    i = int(np.argmin(abs(act.t.values - T_MARK)))
    rx, ry, th = act.x.values[i], act.y.values[i], act.theta.values[i]
    centre = P(rx, ry)
    point = P(rx + S.L_POINT * np.cos(th), ry + S.L_POINT * np.sin(th))
    return ref, rob, centre, point


def ring_hole(ax, centre, r):
    """Clip path = the whole canvas minus a disc (outer square CCW, inner polygon CW)."""
    sq = np.array([[-10, -10], [W + 10, -10], [W + 10, W + 10], [-10, W + 10], [-10, -10]], float)
    a = np.linspace(0, -2 * np.pi, 257)
    disc = np.c_[centre[0] + r * np.cos(a), centre[1] + r * np.sin(a)]
    verts = np.r_[sq, disc]
    codes = ([MPath.MOVETO] + [MPath.LINETO] * 3 + [MPath.CLOSEPOLY]
             + [MPath.MOVETO] + [MPath.LINETO] * 255 + [MPath.CLOSEPOLY])
    return PathPatch(MPath(verts, codes), transform=ax.transData, facecolor="none", edgecolor="none")


def fig_cover(name):
    st = STYLES[name]
    ref, rob, centre, point = geometry()
    fig = plt.figure(figsize=(W / 100, W / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(W, 0)                 # y down, like the SVG
    ax.set_aspect("equal")
    ax.set_axis_off()
    hole = ring_hole(ax, centre, R_RING)
    kw = dict(solid_capstyle="round", solid_joinstyle="round")
    for xs, ys, col, a, lw in [(*ref, st["band"], st["band_alpha"], 10), (*rob, st["path"], 1.0, 4),
                               ([centre[0], point[0]], [centre[1], point[1]], st["ink"], 1.0, 4)]:
        (ln,) = ax.plot(xs, ys, color=col, alpha=a, lw=S.pt(lw), **kw)
        ln.set_clip_path(hole)
    ax.add_patch(Circle(centre, R_RING, facecolor="none", edgecolor=st["ring"], lw=S.pt(4)))
    ax.add_patch(Circle(point, R_DOT, facecolor=st["ink"], edgecolor="none"))
    S.save(fig, f"deck_cover_eight_{name}", dpi=400)


FIGURES = {"on_dark": lambda: fig_cover("on_dark"), "on_light": lambda: fig_cover("on_light")}

if __name__ == "__main__":
    for n in sys.argv[1:] or list(FIGURES):
        print("figure", n, flush=True)
        FIGURES[n]()
