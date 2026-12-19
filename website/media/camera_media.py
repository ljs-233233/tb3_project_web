"""Camera footage and the terrain photo for the website: phone originals -> web files (reads only).

Three phone clips (iPhone 15 Pro: 1080p30 HEVC, HDR (HLG), with sound) film three real runs on the uneven
terrain, and one photo (HEIC) shows that terrain from above: three textured shower mats taped to the carpet.
Each clip started recording about a second before its run, and the clip's recording time matches the run
log's name to the second:

    spiral_lab8_uneven.MOV        17:39:22  ->  runs/slow_uneven/spiral_slow_lab8_20261209-173923        1.68 cm
    spiral_lab8_tuned_uneven.MOV  17:41:52  ->  runs/slow_uneven/spiral_slow_lab8_tuned_20261209-174153  4.74 cm
    rl_pp_smo_spiral.MOV          18:06:39  ->  runs/slow_uneven/spiral_slow_rl_pp_smo_20261209-180640   7.52 cm

These are the runs that the GIFs runs/slow_uneven/spiral_lab8.gif, spiral_lab8_tuned.gif and
spiral_rl_pp_smo.gif show (gif_runs.csv), so each clip plays beside that GIF's replay,
docs/assets/runs/slow_uneven/<stem>.mp4.

TRIM cuts each clip so that its t = 0 is the replay's t = 0 (the run's first tick, from which live_plot draws
the odometry in real time). It was measured, not guessed: tracking the robot against the floor in the footage
gives the frame where it starts to move and the frame where it stops; the run's log gives the commands and the
odometry at those moments. Start and stop agree to about 0.05 s, and the replay has 10 frames per second.

Output: H.264, 960 x 540, 30 fps, tone-mapped from HLG to SDR (BT.709), no audio track and no metadata (the
phone records the GPS position); poster = the first frame. Photo: Display P3 -> sRGB, cropped to the mats,
WebP, no metadata.

    python website/media/camera_media.py                  # the three clips and the photo
    python website/media/camera_media.py --src <folder>   # where the originals are (default website/media/originals)

The originals stay out of git (website/.gitignore): they are about 150 MB and carry the phone's GPS position.

Needs an ffmpeg with zscale (imageio-ffmpeg's build has it; otherwise ffmpeg on PATH), Pillow and pillow-heif.
"""
import argparse
import io
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageCms

ROOT = Path(__file__).resolve().parents[2]
ORIGINALS = ROOT / "website" / "media" / "originals"   # git-ignored
VIDEO_OUT = ROOT / "docs" / "assets" / "video"
IMG_OUT = ROOT / "docs" / "assets" / "img"

# original clip -> (web name, seconds cut from the start so that t = 0 is the run's first tick)
CLIPS = {
    "spiral_lab8_uneven.MOV": ("camera_spiral_lab8_uneven", 0.75),
    "spiral_lab8_tuned_uneven.MOV": ("camera_spiral_lab8_tuned_uneven", 0.95),
    "rl_pp_smo_spiral.MOV": ("camera_spiral_rl_pp_smo_uneven", 0.70),
}
PHOTO = ("uneven_terrain.HEIC", "uneven-terrain.webp", (850, 760, 5100, 4160), 1200)   # crop box, width

TONEMAP = ("zscale=tin=arib-std-b67:min=bt2020nc:pin=bt2020:rin=tv:t=linear:npl=100,format=gbrpf32le,"
           "zscale=p=bt709,tonemap=tonemap=mobius:param=0.3:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return shutil.which("ffmpeg") or "ffmpeg"


def clip(src, name, trim):
    out = VIDEO_OUT / f"{name}.mp4"
    subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{trim:.2f}", "-i", str(src),
                    "-map", "0:v:0", "-an", "-dn", "-sn", "-map_metadata", "-1", "-map_chapters", "-1",
                    "-vf", TONEMAP + ",scale=960:540:flags=lanczos,hqdn3d=1.5:1.5:6:6",
                    "-c:v", "libx264", "-preset", "slow", "-crf", "29", "-profile:v", "high", "-level", "4.0",
                    "-pix_fmt", "yuv420p", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-colorspace", "bt709", "-movflags", "+faststart", str(out)], check=True)
    poster = out.with_suffix(".jpg")
    subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(out), "-frames:v", "1",
                    "-q:v", "4", str(poster)], check=True)
    print(f"{out.relative_to(ROOT)}: {out.stat().st_size / 1024:.0f} KB (cut {trim:.2f} s); "
          f"poster {poster.stat().st_size / 1024:.0f} KB")


def photo(src, name, box, width):
    import pillow_heif
    pillow_heif.register_heif_opener()
    im = Image.open(src)
    icc = im.info.get("icc_profile")
    if icc:
        im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                       ImageCms.createProfile("sRGB"), outputMode="RGB")
    im = im.convert("RGB").crop(box)
    im = im.resize((width, round(width * im.height / im.width)), Image.LANCZOS)
    out = IMG_OUT / name
    im.save(out, "WEBP", quality=78, method=6)     # no exif, no icc: plain sRGB, no GPS
    print(f"{out.relative_to(ROOT)}: {im.width} x {im.height}, {out.stat().st_size / 1024:.0f} KB")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=ORIGINALS, help="folder with the phone originals")
    a = ap.parse_args()
    for orig, (name, trim) in CLIPS.items():
        clip(a.src / orig, name, trim)
    orig, name, box, width = PHOTO
    photo(a.src / orig, name, box, width)


if __name__ == "__main__":
    main()
