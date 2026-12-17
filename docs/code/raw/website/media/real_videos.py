"""Real-robot videos for the website, built from the team's run GIFs (read-only).

Every run GIF in runs/{real,slower_real,slow_uneven}/ was recorded live by the `live_plot` ROS node
during a real run (ros2_ws/src/tb3_tracking/tb3_tracking/live_plot.py): an animated plot of the
robot's logged WHEEL ODOMETRY over the reference (576 x 576 px, 10 fps, real time, last frame held
2 s). It is not camera footage, and each GIF shows the LAST run of its file name (repeats overwrote
it). Which logged run each GIF shows was verified frame-by-frame for the site; the mapping is in
gif_runs.csv next to this file (note runs/real/eight_lab8.gif shows a pure-RL run).

Every panel gets a label strip (deck family colour, controller, the run's logged RMS error of the
tracked point from its JSON log, offset_point_rms_err_cm, and goal or jitter) and every video a
footer that says it is an odometry plot. Numbers are read from the logs at build time.

    python website/media/real_videos.py curated            # the curated set -> docs/assets/video/
    python website/media/real_videos.py curated real_one_run
    python website/media/real_videos.py replays            # all 110 -> docs/assets/runs/<folder>/<gif stem>.mp4|.jpg
                                                           #   (the misnamed eight_lab8.gif: <run id>.mp4|.jpg)
                                                           #           + website/data/run_videos.json

Encoding: H.264 (libx264, yuv420p, faststart, no audio). Posters: JPG of the last frame (the whole
path drawn).
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mediastyle as S  # noqa: E402

ROOT = S.ROOT
VIDEO_OUT = ROOT / "docs" / "assets" / "video"
RUNS_OUT = ROOT / "docs" / "assets" / "runs"
MAP = Path(__file__).with_name("gif_runs.csv")
RUN_VIDEOS_JSON = ROOT / "website" / "data" / "run_videos.json"
P = 576                 # GIF panel size
STRIP = 64              # label strip above each panel
FPS = 10                # the GIFs' frame rate

# Curated videos (names fixed in the site plan). right2: what the strip's second line shows on the right.
CURATED = {
    "real_star_slow_4up": dict(
        cols=2, speeds=(1, 3), right2="goal",
        gifs=["runs/slower_real/star_lab8.gif", "runs/slower_real/star_pp.gif",
              "runs/slower_real/star_rl_lab8_v3.gif", "runs/slower_real/star_rl_pp_v4.gif"]),
    "real_star_lab8_vs_pp": dict(
        cols=2, right2="goal", gifs=["runs/real/star_lab8.gif", "runs/real/star_pp.gif"]),
    "real_spiral_slow_tuned_vs_default": dict(
        cols=2, right2="jitter", gifs=["runs/slower_real/spiral_lab8.gif", "runs/slower_real/spiral_lab8_tuned.gif"]),
    "real_star_slow_rl_v3_vs_v4": dict(
        cols=2, right2="jitter", gifs=["runs/slower_real/star_rl_lab8_v3.gif", "runs/slower_real/star_rl_lab8_v4.gif"]),
    "real_spiral_lab8_vs_pure_rl": dict(
        cols=2, right2="goal", gifs=["runs/real/spiral_lab8.gif", "runs/real/spiral_rl.gif"]),
    "real_spiral_slow_flat_vs_uneven": dict(
        cols=2, right2="goal", detail="floor",
        gifs=["runs/slower_real/spiral_lab8.gif", "runs/slow_uneven/spiral_lab8.gif",
              "runs/slower_real/spiral_rl_lab8_v4.gif", "runs/slow_uneven/spiral_lab8_rl_smo.gif"]),
    "real_one_run": dict(cols=1, right2="goal", gifs=["runs/slower_real/spiral_rl_lab8_v4.gif"]),
}


def load_map():
    with open(MAP) as f:
        return {r["gif"]: r for r in csv.DictReader(f)}


MAPPING = load_map()


# Three Lab 8 sine_slow runs whose floor is uncertain (presentation/figures/fig_real.py:42-47)
FLOOR_UNCERTAIN = {"sine_slow_lab8_20261208-153502", "sine_slow_lab8_20261208-153617",
                   "sine_slow_lab8_20261208-153730"}


def same_config(log):
    """Every logged run in the same folder with the same path and controller name as `log`, oldest
    first: the GIF of a configuration was overwritten by each repeat, so it shows the last of these."""
    d0 = json.loads(log.read_text())
    out = []
    for f in sorted(log.parent.glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if d.get("trajectory") == d0["trajectory"] and d.get("controller") == d0["controller"]:
            when = S.parse_when(f.stem)
            r = dict(run_id=f.stem, date=when.strftime("%Y-%m-%d %H:%M:%S") if when else None,
                     variant=S.variant(d["controller"], when),
                     rms_cm=round(float(d["offset_point_rms_err_cm"]), 4), goal=d["end_reason"] == "goal reached")
            if f.stem in FLOOR_UNCERTAIN:
                r["floor_uncertain"] = True
            out.append(r)
    return sorted(out, key=lambda r: r["date"] or "")


def run_info(gif):
    """Everything the site says about the run a GIF shows, read from the run's own logs."""
    m = MAPPING[gif]
    log = ROOT / m["run_log"]
    d = json.loads(log.read_text())
    df = pd.read_csv(log.with_suffix(".csv"))
    act = (df.t <= d["ref_duration_s"]).values
    when = S.parse_when(log.stem)
    nm = S.names(d["controller"], when)
    return dict(
        gif=gif, run_id=log.stem, log=str(log.relative_to(ROOT)), folder=Path(gif).parent.name,
        controller=d["controller"], family=S.family(d["controller"]), variant=S.variant(d["controller"], when),
        label=nm["long"], short=nm["short"], strip=nm["strip"], detail=nm["detail"],
        path=d["trajectory"], path_label=S.PATHS.get(d["trajectory"], d["trajectory"]),
        floor=m["floor"], floor_note=m["floor_note"], when=when,
        rms_cm=float(d["offset_point_rms_err_cm"]), end_reason=d["end_reason"],
        goal=d["end_reason"] == "goal reached", ref_s=float(d["ref_duration_s"]),
        run_s=float(d["run_duration_s"]), jitter=float(np.mean(np.abs(np.diff(df.w_cmd.values[act])))),
        match=m["match"], same_config=same_config(log))


def rel(path, base=ROOT):
    """Path relative to base when it is inside it (outputs go to docs/), else as given."""
    try:
        return str(Path(path).relative_to(base))
    except ValueError:
        return str(path)


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration,size:stream=width,height",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    return dict(width=int(s["width"]), height=int(s["height"]), duration_s=float(j["format"]["duration"]),
                size_kb=round(int(j["format"]["size"]) / 1024, 1) if "size" in j["format"] else None)


def right_texts(info, mode):
    r1 = f"{S.fmt_cm(info['rms_cm'])} RMS"
    if mode == "jitter":
        return r1, f"jitter {info['jitter']:.3f} rad/s per step"
    return r1, "reached the goal" if info["goal"] else "did not reach the goal"


def context(infos):
    paths = list(dict.fromkeys(i["path_label"] for i in infos))
    floors = list(dict.fromkeys(i["floor"] for i in infos))
    days = list(dict.fromkeys(S.day(i["when"]) for i in infos))
    fl = f"{floors[0]} floor" if len(floors) == 1 else " and ".join(floors) + " floor"
    return f"{' and '.join(paths)}, {fl}, {' and '.join(days)}"


def canvas(panels, cols, foot_left, foot_right, foot_size):
    """White canvas with every label strip and the footer; the GIF panels are overlaid by ffmpeg."""
    n = len(panels)
    rows = (n + cols - 1) // cols
    W = cols * P
    ft = S.footer(W, foot_left, foot_right, size=foot_size)
    H = rows * (STRIP + P) + ft.height
    im = Image.new("RGB", (W, H), S.WHITE)
    pos = []
    for i, p in enumerate(panels):
        x, y = (i % cols) * P, (i // cols) * (STRIP + P)
        im.paste(S.strip(P, *p["strip"]), (x, y))
        pos.append((x, y + STRIP))
    im.paste(ft, (0, rows * (STRIP + P)))
    return im, pos


def encode(gifs, canvas_png, pos, out_mp4, speed=1, crf=26, poster_width=None, poster_q=4):
    T = max(probe(ROOT / g)["duration_s"] for g in gifs)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-loop", "1", "-framerate", str(FPS), "-t", f"{T:.2f}", "-i", str(canvas_png)]
    for g in gifs:
        cmd += ["-i", str(ROOT / g)]
    chains, last = [], "0:v"
    for i, (x, y) in enumerate(pos):
        chains.append(f"[{i + 1}:v]fps={FPS}[g{i}]")
        chains.append(f"[{last}][g{i}]overlay={x}:{y}:eof_action=repeat:format=auto[o{i}]")
        last = f"o{i}"
    tail = f"[{last}]format=yuv420p"
    if speed != 1:
        tail += f",setpts=PTS/{speed},fps={min(FPS * speed, 20)}"
    chains.append(tail + "[v]")
    cmd += ["-filter_complex", ";".join(chains), "-map", "[v]", "-c:v", "libx264", "-preset", "slow",
            "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(out_mp4)]
    subprocess.run(cmd, check=True)
    poster = out_mp4.with_suffix(".jpg")
    vf = ["-vf", f"scale={poster_width}:-2:flags=lanczos"] if poster_width else []
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-sseof", "-0.25", "-i", str(out_mp4),
                    "-frames:v", "1", *vf, "-q:v", str(poster_q), str(poster)], check=True)
    return out_mp4, poster


def build_curated(name, spec, tmp, crf=26):
    infos = [run_info(g) for g in spec["gifs"]]
    panels = []
    for inf in infos:
        r1, r2 = right_texts(inf, spec["right2"])
        detail = f"{inf['floor']} floor, {S.day(inf['when'])}" if spec.get("detail") == "floor" else inf["detail"]
        panels.append(dict(strip=(inf["strip"], detail, r1, r2, inf["family"])))
    outs = []
    for sp in spec.get("speeds", (1,)):
        speed_txt = "real time" if sp == 1 else f"{sp}× speed"
        size = 15 if spec["cols"] == 1 else 17
        im, pos = canvas(panels, spec["cols"], S.REAL_LABEL, f"{context(infos)} · {speed_txt}", size)
        png = Path(tmp) / f"{name}_{sp}.png"
        im.save(png)
        out = VIDEO_OUT / f"{name}{'' if sp == 1 else f'_{sp}x'}.mp4"
        encode(spec["gifs"], png, pos, out, speed=sp, crf=crf, poster_q=5)
        outs.append(dict(name=out.stem, speed=sp, file=out, **probe(out)))
        print(f"{rel(out)}: {outs[-1]['width']}x{outs[-1]['height']}, {outs[-1]['duration_s']:.1f} s, "
              f"{outs[-1]['size_kb']:.0f} KB; poster {out.with_suffix('.jpg').stat().st_size / 1024:.0f} KB", flush=True)
    return infos, outs


# The one misnamed GIF: its replay is named after the run it shows, so the file name does not say Lab 8.
MISLABELED = {"runs/real/eight_lab8.gif": "eight_rl_20261123-172949"}


def replay_out(gif, inf):
    """docs/assets/runs/<folder>/<name>.mp4: the GIF's name, or the shown run's for the misnamed GIF."""
    return RUNS_OUT / inf["folder"] / f"{MISLABELED.get(gif, Path(gif).stem)}.mp4"


def build_replay(gif, tmp, crf=28):
    inf = run_info(gif)
    r1, r2 = right_texts(inf, "goal")
    when = inf["when"]
    detail = f"{inf['path_label']}, {inf['floor']} floor, {S.day(when)} {when:%H:%M}"
    im, pos = canvas([dict(strip=(inf["strip"], detail, r1, r2, inf["family"]))], 1, S.REAL_LABEL, "", 15)
    png = Path(tmp) / f"{inf['folder']}_{Path(gif).stem}.png"
    im.save(png)
    out = replay_out(gif, inf)
    out.parent.mkdir(parents=True, exist_ok=True)
    encode([gif], png, pos, out, crf=crf, poster_width=480, poster_q=5)
    return inf, out


def write_run_videos(entries):
    RUN_VIDEOS_JSON.parent.mkdir(parents=True, exist_ok=True)
    doc = dict(
        about=("One replay per real-robot run GIF in runs/real, runs/slower_real and runs/slow_uneven. Each replay is the "
               "team's live_plot animation: a plot of the robot's logged wheel odometry over the reference, real time, "
               "not camera video. A GIF normally shows the LAST run of its configuration (later repeats overwrote the "
               "file), not the best one; same_config_runs lists every logged run with the same folder, path and "
               "controller name, oldest first, and shown_is_last says whether the replayed run is the last of them (it "
               "is for 109 of the 110; runs/slower_real/spiral_rl_lab8_v4.gif shows the first of two). RMS = logged "
               "RMS error of the tracked point 0.10 m ahead of the axle over the path "
               "(offset_point_rms_err_cm in the run's JSON, t <= path duration); the box inside the plot also counts the "
               "settle time after the path ends, so it can differ for runs that did not reach the goal. Errors are "
               "measured by the robot's own wheel odometry (no ground truth). Jitter = mean |change of the turn command| "
               "between 50 ms steps over the path, rad/s per step, computed from the run's CSV."),
        source="website/media/real_videos.py (mapping GIF -> run log: website/media/gif_runs.csv)",
        total_mp4_kb=round(sum(e["size_kb"] for e in entries), 1),
        total_poster_kb=round(sum(e["poster_kb"] for e in entries), 1),
        replays=entries)
    RUN_VIDEOS_JSON.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print(f"{RUN_VIDEOS_JSON.relative_to(ROOT)}: {len(entries)} replays, "
          f"{doc['total_mp4_kb'] / 1024:.2f} MB video + {doc['total_poster_kb'] / 1024:.2f} MB posters")


def replay_entry(inf, out):
    pr = probe(out)
    gif = inf["gif"]
    e = dict(gif=gif, video=rel(out, ROOT / "docs"), poster=rel(out.with_suffix(".jpg"), ROOT / "docs"),
             folder=inf["folder"], run_id=inf["run_id"], run_log=inf["log"], controller=inf["controller"],
             label=inf["label"], short=inf["short"], family=inf["family"], variant=inf["variant"],
             path=inf["path"], path_label=inf["path_label"], floor=inf["floor"],
             date=inf["when"].strftime("%Y-%m-%d %H:%M:%S"), rms_cm=round(inf["rms_cm"], 4),
             goal=inf["goal"], end_reason=inf["end_reason"], jitter=round(inf["jitter"], 4),
             ref_duration_s=round(inf["ref_s"], 2), width=pr["width"], height=pr["height"],
             duration_s=round(pr["duration_s"], 2), size_kb=pr["size_kb"],
             poster_kb=round(out.with_suffix(".jpg").stat().st_size / 1024, 1), match=inf["match"],
             shown_is_last=inf["same_config"][-1]["run_id"] == inf["run_id"],
             same_config_runs=inf["same_config"])
    if inf["floor_note"]:
        e["floor_note"] = inf["floor_note"]
    if gif in MISLABELED:
        e["flag"] = "mislabeled_gif"
        e["note"] = (f"The GIF's file name says lab8, but it shows the pure-RL run {MISLABELED[gif]} "
                     "(verified from the path and the text box); no Lab 8 run on the figure-eight was logged in runs/real. "
                     "The replay is named after the run it shows.")
    elif inf["folder"] == "slow_uneven" and inf["log"].startswith("runs/real/"):
        e["note"] = "The run's log was filed in runs/real; the GIF in runs/slow_uneven (committed together)."
    if not e["shown_is_last"]:
        later = [r for r in inf["same_config"] if r["date"] > e["date"]]
        e["note"] = (f"Unlike the other GIFs, this one shows an earlier run, not the last of its configuration: the text "
                     f"box matches {inf['run_id']} ({inf['rms_cm']:.2f} cm); the later run"
                     + ("s " if len(later) > 1 else " ")
                     + ", ".join(f"{r['run_id']} ({r['rms_cm']:.2f} cm)" for r in later) + " did not replace it.")
    return e


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curated")
    c.add_argument("names", nargs="*")
    c.add_argument("--crf", type=int, default=26)
    r = sub.add_parser("replays")
    r.add_argument("--only", nargs="*", help="GIF paths (default: all in gif_runs.csv)")
    r.add_argument("--crf", type=int, default=28)
    r.add_argument("--no-json", action="store_true")
    r.add_argument("--json-only", action="store_true", help="rewrite run_videos.json from the existing replays")
    a = ap.parse_args()
    VIDEO_OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if a.cmd == "curated":
            for name in (a.names or list(CURATED)):
                build_curated(name, CURATED[name], tmp, crf=a.crf)
        else:
            gifs = a.only or list(MAPPING)
            entries = []
            for k, g in enumerate(gifs, 1):
                if a.json_only:
                    inf = run_info(g)
                    out = replay_out(g, inf)
                else:
                    inf, out = build_replay(g, tmp, crf=a.crf)
                entries.append(replay_entry(inf, out))
                print(f"[{k}/{len(gifs)}] {rel(out)} {entries[-1]['size_kb']:.0f} KB "
                      f"+ poster {entries[-1]['poster_kb']:.0f} KB", flush=True)
            if not a.no_json:
                write_run_videos(entries)


if __name__ == "__main__":
    main()
