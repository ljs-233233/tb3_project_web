"""Social preview image (og:image) for the website: docs/assets/img/social.png, 1200 x 630.

A frame of the hero video (MuJoCo render of Lab 8 on the figure-eight, docs/assets/video/hero_eight_lab8.mp4,
labelled as simulation on the card) next to the site title in Inter, on the deck's dark ink colour #13151F.

    python website/media/social_image.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mediastyle as S  # noqa: E402

ROOT = S.ROOT
HERO = ROOT / "docs" / "assets" / "video" / "hero_eight_lab8.mp4"
OUT = ROOT / "docs" / "assets" / "img" / "social.png"
W, H = 1200, 630
FRAME_T = 11.6                    # s into the hero video (2x speed): the whole figure-eight drawn
CROP = (300, 125, 980, 705)       # around the path and the robot, without the in-video label card
LIGHT, MUTED, VIOLET = "#F6F5F2", "#A3A8B6", "#A99CFF"


def wrap(dr, text, f, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = f"{cur} {w}".strip()
        if dr.textlength(t, font=f) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "frame.png"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(FRAME_T), "-i", str(HERO),
                        "-frames:v", "1", str(png)], check=True)
        frame = Image.open(png).convert("RGB").crop(CROP)
    cw = 500
    ch = round(frame.height * cw / frame.width)
    frame = frame.resize((cw, ch), Image.LANCZOS)
    im = Image.new("RGB", (W, H), S.INK)
    dr = ImageDraw.Draw(im)
    # picture card on the right, soft shadow, rounded corners
    x0, y0 = W - 64 - cw, (H - ch) // 2
    shadow = Image.new("L", (W, H), 0)
    ImageDraw.Draw(shadow).rounded_rectangle([x0 + 4, y0 + 10, x0 + cw + 4, y0 + ch + 10], radius=18, fill=150)
    im.paste((5, 6, 10), (0, 0), shadow.filter(ImageFilter.GaussianBlur(14)))
    mask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, cw - 1, ch - 1], radius=18, fill=255)
    im.paste(frame, (x0, y0), mask)
    tag_f = S.font(S.SEMIBOLD, 17)
    tag = "MuJoCo simulation · Lab 8 · figure-eight"
    tw = dr.textlength(tag, font=tag_f)
    dr.rounded_rectangle([x0 + 16, y0 + ch - 50, x0 + 16 + tw + 26, y0 + ch - 16], radius=17, fill=S.rgb(S.CARD))
    dr.text((x0 + 29, y0 + ch - 33), tag, font=tag_f, fill=S.rgb(S.TEXT), anchor="lm")
    # text on the left
    left, max_w = 64, x0 - 64 - 48
    y = 118
    dr.text((left, y), "EECS C106A final project · UC Berkeley", font=S.font(S.SEMIBOLD, 21), fill=S.rgb(VIOLET),
            anchor="ls")
    y += 26
    tf = S.font(S.BOLD, 54)
    for ln in wrap(dr, "TurtleBot3 trajectory tracking", tf, max_w):
        y += 62
        dr.text((left, y), ln, font=tf, fill=S.rgb(LIGHT), anchor="ls")
    y += 26
    sf = S.font(S.REGULAR, 25)
    for ln in wrap(dr, "Classical control vs. reinforcement learning, in simulation and on the real robot", sf, max_w):
        y += 36
        dr.text((left, y), ln, font=sf, fill=S.rgb("#D3D6DE"), anchor="ls")
    dr.text((left, H - 64), "Lab 8 · pure pursuit · pure RL · residual RL", font=S.font(S.REGULAR, 20),
            fill=S.rgb(MUTED), anchor="ls")
    # colour keys of the controller families, small, as in the deck
    kx = left
    for fam in ("lab8", "pp", "rl", "rl_lab8", "rl_pp"):
        dr.rounded_rectangle([kx, H - 52, kx + 26, H - 46], radius=3, fill=S.rgb(S.FAMILY[fam]))
        kx += 34
    OUT.parent.mkdir(parents=True, exist_ok=True)
    im.save(OUT, optimize=True)
    print(f"{OUT.relative_to(ROOT)}: {im.size[0]}x{im.size[1]}, {OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
