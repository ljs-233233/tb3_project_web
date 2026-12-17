"""Convert the team's deck figures (presentation/out/*.png, top level only) to WebP for the website.

    python website/media/deck_figures.py            # all -> docs/assets/deck/<name>.webp
    python website/media/deck_figures.py --quality 92 --only real_slow_flat sim_classical_vs_rl

Each figure is scaled to at most 2000 px wide (never up: the half-width figures stay 1600 px),
saved as lossy WebP at quality 92 (method 6; checked at 100 % zoom against lossless: no visible
difference on small text or markers). Figures whose alpha channel is fully opaque (49 of 56: the
warm-paper #F6F5F2 background) are stored as RGB; the 7 transparent ones keep their alpha and are
stored lossless when that is smaller.
The sizes go to website/media/renders/deck_sizes.json (read by make_media_json.py).

Each figure also gets a 700 px wide copy, docs/assets/deck/thumb/<name>.webp (quality 82), for the
gallery under Additional materials: its cards are about 320 CSS px wide, so 700 px is sharp on 2x
screens at about a quarter of the bytes; a click still opens the full figure (data-zoom).

    python website/media/deck_figures.py --thumbs-only  # only the 700 px copies
"""
import argparse
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "presentation" / "out"
OUT = ROOT / "docs" / "assets" / "deck"
SIZES = Path(__file__).with_name("renders") / "deck_sizes.json"
MAX_W = 2000
THUMB_W, THUMB_Q = 700, 82


def convert(png, quality=92, lossless=False, out_dir=OUT):
    im = Image.open(png)
    im.load()
    transparent = im.mode == "RGBA" and im.getchannel("A").getextrema()[0] < 255
    im = im.convert("RGBA" if transparent else "RGB")
    if im.width > MAX_W:
        im = im.resize((MAX_W, round(im.height * MAX_W / im.width)), Image.LANCZOS)
    out = out_dir / f"{png.stem}.webp"
    out.parent.mkdir(parents=True, exist_ok=True)
    import io
    buf = io.BytesIO()
    if lossless:
        im.save(buf, "WEBP", lossless=True, quality=100, method=6, exact=False)
        encoding = "lossless"
    else:
        im.save(buf, "WEBP", quality=quality, alpha_quality=100, method=6)
        encoding = f"lossy q{quality}"
        if transparent:            # transparent figures: lossless is often smaller, and exact
            alt = io.BytesIO()
            im.save(alt, "WEBP", lossless=True, quality=100, method=6, exact=False)
            if alt.tell() <= buf.tell():
                buf, encoding = alt, "lossless"
    out.write_bytes(buf.getvalue())
    src = Image.open(png).size
    return dict(name=png.stem, file=f"assets/deck/{out.name}", width=im.width, height=im.height,
                source=str(png.relative_to(ROOT)), source_px=list(src), transparent=transparent, encoding=encoding,
                size_kb=round(out.stat().st_size / 1024, 1))


def thumb(png, out_dir=OUT):
    """The 700 px gallery copy of one figure (same alpha rule as convert)."""
    import io
    im = Image.open(png)
    im.load()
    transparent = im.mode == "RGBA" and im.getchannel("A").getextrema()[0] < 255
    im = im.convert("RGBA" if transparent else "RGB")
    if im.width > THUMB_W:
        im = im.resize((THUMB_W, round(im.height * THUMB_W / im.width)), Image.LANCZOS)
    out = out_dir / "thumb" / f"{png.stem}.webp"
    out.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=THUMB_Q, alpha_quality=100, method=6)
    if transparent:
        alt = io.BytesIO()
        im.save(alt, "WEBP", lossless=True, quality=100, method=6, exact=False)
        if alt.tell() <= buf.tell():
            buf = alt
    out.write_bytes(buf.getvalue())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--lossless", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--thumbs-only", action="store_true", help="write only the 700 px gallery copies")
    a = ap.parse_args()
    pngs = sorted(SRC.glob("*.png"))
    if a.only:
        pngs = [p for p in pngs if p.stem in a.only]
    thumbs = [thumb(p, a.out) for p in pngs]
    print(f"{len(thumbs)} gallery copies ({THUMB_W} px), {sum(t.stat().st_size for t in thumbs) / 1024 / 1024:.2f} MB")
    if a.thumbs_only:
        return
    rows = []
    for p in pngs:
        r = convert(p, a.quality, a.lossless, a.out)
        rows.append(r)
        print(f"{r['file']:45s} {r['width']}x{r['height']} {'RGBA' if r['transparent'] else 'RGB '} {r['size_kb']:7.1f} KB")
    print(f"{len(rows)} figures, {sum(r['size_kb'] for r in rows) / 1024:.2f} MB")
    if not a.only and a.out == OUT:
        SIZES.parent.mkdir(parents=True, exist_ok=True)
        SIZES.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
