"""Shared look and data helpers for every presentation figure.

Every figure is drawn at the exact size it will occupy on the 1920x1080 slide
(sizes in slide pixels) and saved at 2x, so text sizes below are slide pixels.

    import sys; sys.path.insert(0, "presentation/figures")
    import style as S
    fig, ax = S.new_fig(1664, 640)
    ...
    S.save(fig, "real_headline")          # -> presentation/out/real_headline.png

Backgrounds are TRANSPARENT: save() clears the figure and every paper-coloured Axes
(team request, Dec 10: all figures from now on). The colours below assume the light
#F6F5F2 slide surface, so place figures on a light background.

Colour rules (dataviz method; palette validated with validate_palette.js, light mode,
surface #F6F5F2: all checks pass, adjacent CVD dE >= 11.8; the four light hues are
under 3:1 contrast, so every chart that uses them direct-labels its series):
  * colour follows the ENTITY (controller family), never its rank or position;
  * text is never drawn in a series colour (labels use TEXT / TEXT2; a coloured
    marker or line key beside the text carries identity);
  * at most 3 colours in a scatter/strip where every pair can touch; otherwise
    put the entity on an axis (rows/columns) and use colour only as a redundant cue;
  * one y-axis per plot (never twin axes); errors that span decades use a log axis
    with dots, never bars (bars must start at zero);
  * gridlines are solid hairlines (GRID); no chart borders/boxes; no titles that
    state a conclusion: the title says what is shown, the slide says what it means.
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]          # repo root
PRES = ROOT / "presentation"
OUT = PRES / "out"
DATA = PRES / "data"
NOTES = PRES / "notes"
RUNS = ROOT / "runs"
TRAJ_DIR = ROOT / "trajectories"
for _d in (OUT, DATA, NOTES):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- deck colours
PAPER = "#F6F5F2"     # light slide background = chart surface (charts sit directly on it)
PAPER2 = "#ECEAE4"    # second light tone (alternate slides / panels)
CARD = "#FCFCFA"      # card fill on light slides
INK = "#13151F"       # dark slides
TEXT = "#1C1F2A"      # primary ink on light
TEXT2 = "#5B6170"     # secondary ink: ticks, axis titles, legend, notes (5.6:1 on PAPER)
GRID = "#E3E1DB"      # hairline grid, one step off the surface
AXIS = "#C4C1B9"      # baseline / axis line
REF = "#A3A6AE"       # reference (ideal) path: neutral grey, drawn under the data
ACCENT = "#5B47E0"    # deck accent (eyebrows, highlights); not a data colour

# categorical slots, in this fixed order (validated); slot 7/8 unused in charts
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = SLOT
# sequential (one hue, light -> dark) for heat maps / magnitude
SEQ_BLUE = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
            "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
# diverging blue <-> red with neutral grey midpoint
DIV = ["#1757ac", "#338ced", "#84b9f3", "#efefef", "#f2a3a3", "#ec4647", "#b32627"]
# status (reserved for good / bad meaning, always with a word or icon beside it)
GOOD, WARNING, SERIOUS, CRITICAL = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"

# ---------------------------------------------------------------- controllers
# Family = colour. Variant = marker (and the label suffix).
FAMILIES = {
    "lab8":    dict(label="Lab 8",              color=BLUE),
    "pp":      dict(label="Pure pursuit",       color=ORANGE),
    "rl_lab8": dict(label="RL + Lab 8",         color=AQUA),
    "rl_pp":   dict(label="RL + pure pursuit",  color=YELLOW),
    "rl":      dict(label="Pure RL",            color=MAGENTA),
}
FAMILY_ORDER = ["lab8", "pp", "rl_lab8", "rl_pp", "rl"]

# When rl_lab8.npz / rl_pp.npz were replaced (merge 338e6a2, 2026-12-09 12:34 -0800):
# runs logged before this used the first (Nov 24) residual policies, after it the
# Dec 9 hand-set retrain. Lab-PC log names carry local (Pacific) time.
RETRAIN_CUTOFF = datetime(2026, 12, 9, 12, 34)

VARIANTS = {
    # key: (label suffix, marker, filled)
    "base":    ("",                       "o", True),
    "tuned":   (" · Optuna-tuned gains",  "D", False),
    "v1":      (" v1 (Nov 24)",           "o", True),
    "handset": (" · Dec 9 retrain",       "P", True),
    "v2":      (" v2",                    "s", True),
    "op":      (" · Optuna settings (v3)", "^", True),
    "smo":     (" · late-pose data (v4)",  "v", True),
    "v5":      (" · terrain-trained (v5)", "*", True),
    "imu":     (" · IMU terrain",         "X", True),
}


def parse_run_time(name: str):
    """'star_slow_rl_lab8_v3_20261208-141649' -> datetime, or None."""
    tail = name.rsplit("_", 1)[-1]
    try:
        return datetime.strptime(tail, "%Y%m%d-%H%M%S")
    except ValueError:
        return None


def controller_meta(controller: str, when: datetime | None = None) -> dict:
    """Canonical description of a logged controller name.

    Returns dict(name, family, variant, label, color, marker, filled).
    `when` (the run's timestamp) disambiguates rl_lab8 / rl_pp, whose policy file
    was replaced on 2026-12-09 (see RETRAIN_CUTOFF)."""
    c = controller
    if c == "rl":
        fam, var = "rl", "base"
    elif c in ("lab8", "lab8_shift"):
        fam, var = "lab8", "base"
    elif c == "pp":
        fam, var = "pp", "base"
    elif c in ("lab8_tuned", "pp_tuned"):
        fam, var = c[:-6], "tuned"
    elif c.endswith("_terrain"):
        fam = "lab8" if c.startswith("lab8") else "pp"
        var = "imu" if "imu" in c else "tuned"
    else:
        fam = "rl_lab8" if c.startswith("rl_lab8") else "rl_pp" if c.startswith("rl_pp") else "rl"
        suffix = c[len(fam):].lstrip("_")
        if suffix in ("v3", "op"):
            var = "op"
        elif suffix in ("v4", "smo"):
            var = "smo"
        elif suffix == "v2":
            var = "v2"
        elif suffix == "v5":
            var = "v5"
        elif suffix == "":
            var = "handset" if (when is not None and when >= RETRAIN_CUTOFF) else "v1"
        else:
            var = suffix
    lab, marker, filled = VARIANTS.get(var, (" " + var, "o", True))
    f = FAMILIES[fam]
    return dict(name=c, family=fam, variant=var, label=f["label"] + lab, family_label=f["label"],
                color=f["color"], marker=marker, filled=filled)


# ---------------------------------------------------------------- matplotlib setup
def pt(px: float) -> float:
    """Slide pixels -> points (figures are laid out at 100 dpi)."""
    return px * 0.72


FS = dict(tick=24, label=26, legend=24, title=28, note=24, small=22)  # slide px; 22 only for dense tick labels


def setup():
    plt.rcParams.update({
        "font.family": "Inter",
        "font.size": pt(24),
        "text.color": TEXT,
        "axes.facecolor": PAPER,
        "figure.facecolor": PAPER,
        "savefig.facecolor": "none",           # figures are saved transparent (see save)
        "axes.edgecolor": AXIS,
        "axes.linewidth": pt(1.5),
        "axes.labelcolor": TEXT2,
        "axes.labelsize": pt(FS["label"]),
        "axes.titlesize": pt(FS["title"]),
        "axes.titleweight": "semibold",
        "axes.titlecolor": TEXT,
        "axes.titlelocation": "left",
        "axes.titlepad": pt(14),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": pt(1.5),
        "grid.linestyle": "-",
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": TEXT2,
        "ytick.labelcolor": TEXT2,
        "xtick.labelsize": pt(FS["tick"]),
        "ytick.labelsize": pt(FS["tick"]),
        "xtick.major.size": pt(6),
        "ytick.major.size": pt(6),
        "xtick.major.width": pt(1.5),
        "ytick.major.width": pt(1.5),
        "legend.fontsize": pt(FS["legend"]),
        "legend.frameon": False,
        "legend.labelcolor": TEXT2,
        "legend.handlelength": 1.6,
        "lines.linewidth": pt(3),
        "lines.markersize": pt(12),
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "patch.linewidth": 0,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "axes.prop_cycle": matplotlib.cycler(color=SLOT[:6]),
        "svg.fonttype": "none",
    })


setup()


def new_fig(w_px: int, h_px: int, nrows=1, ncols=1, **kw):
    """Figure of exactly w_px x h_px slide pixels (saved at 2x)."""
    kw.setdefault("layout", "constrained")
    fig, ax = plt.subplots(nrows, ncols, figsize=(w_px / 100, h_px / 100), **kw)
    return fig, ax


def clear_background(fig) -> None:
    """Make the background transparent: the figure, every subfigure, and each Axes whose face is the
    paper colour. An Axes given another face on purpose (e.g. a PAPER2 highlight panel) keeps it."""
    stack = [fig]
    while stack:
        f = stack.pop()
        f.patch.set_facecolor("none")
        stack.extend(getattr(f, "subfigs", []))
    for ax in fig.get_axes():
        if matplotlib.colors.same_color(ax.get_facecolor(), PAPER):
            ax.set_facecolor("none")


def save(fig, name: str, crop=None, close=True, **kw) -> Path:
    """Save to presentation/out/<name>.png at 2x with a TRANSPARENT background, and close.

    Every figure is saved transparent (the team's standing request, Dec 10): on the deck's paper-coloured
    slides it looks the same, and it can be placed on any other background. PAPER is still used where a
    mark needs a surface ring or gap. Extra keywords go to savefig (e.g. bbox_inches="tight", dpi=400).
    crop=<slide px>: trim the empty margin to the drawn (non-transparent) pixels plus that much padding.
    Exact, unlike bbox_inches="tight", which keeps every Axes' whole box. close=False keeps the figure open
    (to save another view of it)."""
    p = OUT / f"{name}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    clear_background(fig)
    dpi = kw.pop("dpi", 200)
    if crop is None:
        fig.savefig(p, dpi=dpi, facecolor="none", edgecolor="none", **kw)
    else:
        import io
        from PIL import Image
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor="none", edgecolor="none", **kw)
        im = Image.open(buf)
        im.load()
        box = im.getchannel("A").getbbox()
        if box is not None:
            k = round(crop * dpi / 100)
            im = im.crop((max(box[0] - k, 0), max(box[1] - k, 0), min(box[2] + k, im.width),
                          min(box[3] + k, im.height)))
        im.save(p, dpi=(dpi, dpi))
    if close:
        plt.close(fig)
    return p


def mark(ax, x, y, meta: dict, size_px=16, **kw):
    """Scatter with a controller's colour/marker; 2px surface ring (dataviz spec)."""
    face = meta["color"] if meta.get("filled", True) else PAPER
    return ax.scatter(x, y, s=pt(size_px) ** 2, marker=meta["marker"], facecolor=face,
                      edgecolor=meta["color"] if not meta.get("filled", True) else PAPER,
                      linewidths=pt(2.5) if not meta.get("filled", True) else pt(2), zorder=3, **kw)


def clean_axes(ax, grid_axis="y"):
    """Hairline grid on one axis only."""
    ax.grid(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis)


# ---------------------------------------------------------------- data helpers
L_POINT = 0.10        # tracked point, m ahead of the robot centre (all controllers)
V_MAX, W_MAX = 0.22, 2.0


def load_traj(name: str) -> dict:
    """Shared reference trajectory: t, x, y, xd, yd (velocity), th, thd of the 0.10 m point path."""
    d = np.load(TRAJ_DIR / f"{name}.npz")
    r = d["ref"].astype(float)
    dt = float(d["dt"])
    t = np.arange(len(r)) * dt
    return dict(t=t, x=r[:, 0], y=r[:, 1], xdot=r[:, 2], ydot=r[:, 3], th=r[:, 4], thdot=r[:, 5],
                dt=dt, family=str(d["family"]), duration=(len(r) - 1) * dt)


def load_run(csv_path) -> "pd.DataFrame":
    """A ROS-node run log (Gazebo or real robot) with the tracked-point error added.

    err_cm: |p - p_d|, p = (x + l cos th, y + l sin th), exactly as track.py's summary
    (RMS over t <= ref duration gives offset_point_rms_err_cm in the .json).
    Pose = what the controller used (wheel odometry unless pose_source=artag), so this is
    odometry-measured error, not ground truth."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    df["px"] = df.x + L_POINT * np.cos(df.theta)
    df["py"] = df.y + L_POINT * np.sin(df.theta)
    df["err_cm"] = np.hypot(df.px - df.x_d, df.py - df.y_d) * 100
    df["sat"] = (df.v_cmd.abs() >= 0.2199) | (df.w_cmd.abs() >= W_MAX - 1e-4)
    return df


def run_summary(json_path) -> dict:
    return json.loads(Path(json_path).read_text())


def rms(a) -> float:
    a = np.asarray(a, float)
    return float(math.sqrt(np.mean(a ** 2)))
