"""The team's chart style (presentation/figures/style.py) resized for the web.

Same colours, controller families, markers and rules as the deck (dataviz method: colour follows
the controller family, text never in a series colour, one y-axis, hairline grid, log axis with dots
when errors span decades). Only sizes change: figures are laid out in CSS pixels at 100 dpi and
saved at 2x for sharp screens, with a transparent background (they sit on the paper colour).

    import webstyle as W
    fig, ax = W.new_fig(1000, 420)
    ...
    W.save(fig, "results_overview")      # -> docs/assets/fig/results_overview.png
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "presentation" / "figures"))
import style as S  # noqa: E402  (team style: colours, families, data helpers)

OUT = ROOT / "docs" / "assets" / "fig"

# web text sizes in CSS px (rendered at 1x; saved at 2x)
FS = dict(tick=12.5, label=13.5, legend=13, title=15, note=12.5, small=11.5)


def px(v):
    """CSS pixels -> points at 100 dpi."""
    return v * 0.72


def setup():
    S.setup()
    plt.rcParams.update({
        "font.size": px(13),
        "axes.labelsize": px(FS["label"]),
        "axes.titlesize": px(FS["title"]),
        "axes.titlepad": px(10),
        "axes.linewidth": px(1),
        "grid.linewidth": px(1),
        "xtick.labelsize": px(FS["tick"]),
        "ytick.labelsize": px(FS["tick"]),
        "xtick.major.size": px(4),
        "ytick.major.size": px(4),
        "xtick.major.width": px(1),
        "ytick.major.width": px(1),
        "legend.fontsize": px(FS["legend"]),
        "lines.linewidth": px(2),
        "lines.markersize": px(8),
        "savefig.dpi": 200,
    })


setup()

# re-export the team's palette and helpers
PAPER, PAPER2, CARD, TEXT, TEXT2, GRID, AXIS, REF, ACCENT = (S.PAPER, S.PAPER2, S.CARD, S.TEXT, S.TEXT2,
                                                           S.GRID, S.AXIS, S.REF, S.ACCENT)
FAMILIES, FAMILY_ORDER, controller_meta = S.FAMILIES, S.FAMILY_ORDER, S.controller_meta
load_traj, load_run, run_summary, rms = S.load_traj, S.load_run, S.run_summary, S.rms
L_POINT, V_MAX, W_MAX = S.L_POINT, S.V_MAX, S.W_MAX


def new_fig(w_px, h_px, nrows=1, ncols=1, **kw):
    """Figure of w_px x h_px CSS pixels."""
    kw.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, figsize=(w_px / 100, h_px / 100), **kw)


def mark(ax, x, y, meta, size_px=9, **kw):
    """Controller marker with a 2 px surface ring (dataviz spec)."""
    filled = meta.get("filled", True)
    return ax.scatter(x, y, s=px(size_px) ** 2 * 1.9, marker=meta["marker"],
                      facecolor=meta["color"] if filled else PAPER,
                      edgecolor=PAPER if filled else meta["color"],
                      linewidths=px(2) if filled else px(2.2), zorder=3, **kw)


def save(fig, name, crop=8):
    """docs/assets/fig/<name>.png at 2x, transparent, trimmed to the drawing plus `crop` px."""
    import io
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    S.clear_background(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor="none", edgecolor="none")
    plt.close(fig)
    im = Image.open(buf)
    im.load()
    box = im.getchannel("A").getbbox()
    if box is not None and crop is not None:
        k = crop * 2
        im = im.crop((max(box[0] - k, 0), max(box[1] - k, 0), min(box[2] + k, im.width), min(box[3] + k, im.height)))
    p = OUT / f"{name}.png"
    im.save(p, optimize=True)
    print(f"{p.relative_to(ROOT)}: {im.width // 2}x{im.height // 2} css px, {p.stat().st_size / 1024:.0f} KB")
    return p
