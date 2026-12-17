"""Shared look of the site's videos and images: the team's deck colours and names
(presentation/figures/style.py), the Inter font, and the label strips / footers that every
video panel carries so a clip says what it is even when it is opened on its own.

Used by real_videos.py (real-robot odometry animations), render_sim.py (MuJoCo renders)
and make_assets.py (social image, course layout).
"""
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
FONT_DIR = Path("/usr/share/fonts/opentype/inter")
SEMIBOLD = str(FONT_DIR / "Inter-SemiBold.otf")
REGULAR = str(FONT_DIR / "Inter-Regular.otf")
BOLD = str(FONT_DIR / "Inter-Bold.otf")

# deck colours (presentation/figures/style.py:54-85)
FAMILY = {"lab8": "#257de0", "pp": "#f47230", "rl_lab8": "#00b894", "rl_pp": "#f2a600", "rl": "#ee7fac"}
PAPER, PAPER2, CARD, INK = "#F6F5F2", "#ECEAE4", "#FCFCFA", "#13151F"
TEXT, TEXT2, GRID, AXIS, REF, ACCENT = "#1C1F2A", "#5B6170", "#E3E1DB", "#C4C1B9", "#A3A6AE", "#5B47E0"
WHITE = "#FFFFFF"

# rl_lab8.npz / rl_pp.npz were replaced by the Dec 9 retrain at this time (style.py:87-90)
RETRAIN_CUTOFF = datetime(2026, 12, 9, 12, 34)

REAL_LABEL = "Real robot · animated plot of logged wheel odometry, not camera video"
SIM_LABEL = "MuJoCo simulation"

PATHS = {  # trajectory key -> how the site names it
    "eight": "figure-eight", "sine": "sine", "spiral": "spiral", "star": "half-size star",
    "star_round": "rounded star", "star_full": "full-size star",
    "sine_slow": "slow sine", "spiral_slow": "slow spiral", "star_slow": "slow star",
    "star_round_slow": "slow rounded star",
}


def rgb(hex_):
    h = hex_.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def family(controller):
    c = controller
    if c.startswith("rl_lab8"):
        return "rl_lab8"
    if c.startswith("rl_pp"):
        return "rl_pp"
    if c == "rl":
        return "rl"
    return "pp" if c.startswith("pp") else "lab8"


def variant(controller, when=None):
    """'base', 'tuned', 'v1', 'dec9', 'v2', 'v3', 'v4', 'v5' (style.py controller_meta, site wording)."""
    c = controller
    if c in ("lab8", "pp", "rl", "lab8_shift"):
        return "base"
    if c.endswith("_tuned"):
        return "tuned"
    suffix = c[len(family(c)):].lstrip("_")
    if suffix in ("v3", "op"):
        return "v3"
    if suffix in ("v4", "smo"):
        return "v4"
    if suffix in ("v2", "v5"):
        return suffix
    if suffix == "":
        return "dec9" if (when is not None and when >= RETRAIN_CUTOFF) else "v1"
    return suffix


def names(controller, when=None):
    """Site names of a logged controller (PLAN section 3): long, short, and the two lines of a
    video label strip (name, detail)."""
    fam, var = family(controller), variant(controller, when)
    if fam in ("lab8", "pp"):
        base_long = "Lab 8" if fam == "lab8" else "Pure pursuit"
        base_short = "Lab 8" if fam == "lab8" else "PP"
        if var == "tuned":
            return dict(long=f"{base_long} · Optuna-tuned gains", short=f"{base_short} tuned",
                        strip=f"{base_long}, tuned gains",
                        detail="gains tuned in simulation (k ≈ 8.5)" if fam == "lab8"
                        else "gains tuned in simulation (k_v 12.7 /s)")
        return dict(long="Lab 8 (point-offset controller, gains k = 1)" if fam == "lab8" else "Pure pursuit",
                    short=base_short, strip=base_long,
                    detail="point-offset controller, gain k = 1" if fam == "lab8"
                    else "adapted: timed carrot 0.4 s ahead")
    if fam == "rl":
        return dict(long="Pure RL", short="Pure RL", strip="Pure RL", detail="network outputs v and ω directly")
    long_base = "RL + Lab 8" if fam == "rl_lab8" else "RL + pure pursuit"
    short_base = "RL+Lab 8" if fam == "rl_lab8" else "RL+PP"
    tag = {"v1": ("v1 (Nov 24)", "v1", "v1", "first residual policy (Nov 24)"),
           "dec9": ("· Dec 9 retrain", "Dec 9", "Dec 9", "Dec 9 retrain, fresh-pose training"),
           "v2": ("v2", "v2", "v2", "smaller correction band (Dec 6)"),
           "v3": ("v3 · Optuna settings", "v3", "v3", "Optuna settings, fresh-pose training"),
           "v4": ("v4 · late-pose data", "v4", "v4", "trained on late poses"),
           "v5": ("v5 · terrain-trained (simulation only)", "v5", "v5", "terrain-trained, simulation only")}[var]
    return dict(long=f"{long_base} {tag[0]}", short=f"{short_base} {tag[1]}", strip=f"{long_base} {tag[2]}",
                detail=tag[3])


def fmt_cm(x):
    """Errors in cm: 2 decimals, 1 decimal at >= 10 cm (site number style)."""
    return f"{x:.1f} cm" if x >= 10 else f"{x:.2f} cm"


def parse_when(stem):
    try:
        return datetime.strptime(stem.rsplit("_", 1)[-1], "%Y%m%d-%H%M%S")
    except ValueError:
        return None


def day(when):
    return f"{when:%b} {when.day}"


def font(path, size):
    return ImageFont.truetype(path, size)


def _fit(draw, text, path, size, max_w, min_size=12):
    """Largest font size <= size whose text fits max_w (shrinks long labels instead of clipping)."""
    while size > min_size and draw.textlength(text, font=font(path, size)) > max_w:
        size -= 1
    return font(path, size)


def strip(width, name, detail, right1, right2, fam, height=64, bg=WHITE, scale=1.0):
    """Label strip above a video panel: colour key + controller (line 1, semibold), detail (line 2),
    right-aligned value (e.g. '1.67 cm RMS') and a second right-aligned note. Returns an RGB image."""
    s = scale
    im = Image.new("RGB", (width, round(height * s)), bg)
    dr = ImageDraw.Draw(im)
    pad, sw = round(16 * s), round(16 * s)
    y1, y2 = round(33 * s), round(55 * s)
    f_r1 = font(SEMIBOLD, round(20 * s))
    f_r2 = font(REGULAR, round(16 * s))
    w_r1 = dr.textlength(right1, font=f_r1) if right1 else 0
    w_r2 = dr.textlength(right2, font=f_r2) if right2 else 0
    x0 = pad + sw + round(10 * s)
    f1 = _fit(dr, name, SEMIBOLD, round(22 * s), width - x0 - pad - w_r1 - round(14 * s))
    f2 = _fit(dr, detail, REGULAR, round(16 * s), width - x0 - pad - w_r2 - round(14 * s))
    dr.rounded_rectangle([pad, y1 - round(15 * s), pad + sw, y1 - round(15 * s) + sw], radius=round(3 * s),
                         fill=rgb(FAMILY[fam]))
    dr.text((x0, y1), name, font=f1, fill=rgb(TEXT), anchor="ls")
    if detail:
        dr.text((x0, y2), detail, font=f2, fill=rgb(TEXT2), anchor="ls")
    if right1:
        dr.text((width - pad, y1), right1, font=f_r1, fill=rgb(TEXT), anchor="rs")
    if right2:
        dr.text((width - pad, y2), right2, font=f_r2, fill=rgb(TEXT2), anchor="rs")
    return im


def footer(width, left, right="", height=40, size=17, bg=WHITE, rule=True):
    """One-line footer (wraps to two lines when it does not fit): what the viewer is looking at."""
    probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))
    f = font(REGULAR, size)
    pad = 16
    lines = [left]
    full = left + (" · " + right if right else "")
    if probe.textlength(full, font=f) <= width - 2 * pad:
        lines = [full]
    else:
        lines = [left, right] if right else _wrap(probe, left, f, width - 2 * pad)
    lh = round(size * 1.35)
    h = max(height, lh * len(lines) + 16)
    h += h % 2
    im = Image.new("RGB", (width, h), bg)
    dr = ImageDraw.Draw(im)
    if rule:
        dr.line([(0, 0), (width, 0)], fill=rgb(GRID), width=1)
    y = (h - lh * len(lines)) / 2 + size
    for ln in lines:
        dr.text((pad, y), ln, font=f, fill=rgb(TEXT2), anchor="ls")
        y += lh
    return im


def _wrap(dr, text, f, max_w):
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if dr.textlength(t, font=f) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]
