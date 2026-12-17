"""Write website/data/media.json: every curated video, deck figure, 3D model and CAD file of the site,
with sizes measured from the files, honest labels, run numbers read from the logs or renders, and
draft captions (what to notice, with the numbers).

    python website/media/make_media_json.py

Inputs: docs/assets/** (probed), the run logs (via real_videos.run_info), website/media/renders/*.json
(written by render_sim.py, deck_figures.py, course_assets.py), presentation/out/*_manifest.json
(the deck figures' own shows / takeaway / caveats) and the repo's simulator tables in results/ (to
check that each MuJoCo render reproduces them).
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mediastyle as S  # noqa: E402
import real_videos as RV  # noqa: E402

ROOT = S.ROOT
DOCS = ROOT / "docs"
RENDERS = Path(__file__).with_name("renders")
OUT = ROOT / "website" / "data" / "media.json"
REAL = "Real robot · odometry animation"
SIM = "MuJoCo simulation"
ODO = ("Plot of the robot's logged wheel odometry drawn live during the run (the team's live_plot node), not "
       "camera video; errors are odometry errors, so wheel slip and drift do not show.")
LEGEND = ("Dashed grey: reference; red: the tracked point 10 cm ahead of the axle; faint blue: robot centre; "
          "blue disc: the robot; black ring: where the point should be now.")


# ------------------------------------------------------------------ helpers
def probe(path):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                   "stream=width,height,r_frame_rate,codec_name,pix_fmt:format=duration,size",
                                   "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout)
    s = j["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return dict(width=int(s["width"]), height=int(s["height"]), duration_s=round(float(j["format"]["duration"]), 2),
                size_kb=round(int(j["format"]["size"]) / 1024, 1), fps=round(int(num) / int(den), 2),
                codec=f"{s['codec_name']} {s['pix_fmt']}")


def kb(path):
    return round(Path(path).stat().st_size / 1024, 1)


def md_tables(path):
    """{section title: {row label: {column: float}}} for the markdown tables of a results file."""
    out, title, header = {}, None, None
    for line in Path(path).read_text().splitlines():
        if line.startswith("#"):
            title, header = line.lstrip("#").strip(), None
        elif line.startswith("|") and title:
            cells = [c.strip().strip("*") for c in line.strip("|").split("|")]
            if header is None:
                header = cells
            elif not set(cells[0]) <= set("-: "):
                row = {}
                for h, c in zip(header[1:], cells[1:]):
                    try:
                        row[h] = float(c)
                    except ValueError:
                        pass
                out.setdefault(title, {})[cells[0]] = row
    return out


CVR = md_tables(ROOT / "results" / "classical_vs_rl.md")
CMP = md_tables(ROOT / "results" / "controllers_compare.md")
MJ_SLOW = CVR["slow paths (fit the real wheel speed), MuJoCo"]
RL_SLOW = CVR["slow paths (fit the real wheel speed), real-like"]
MJ_SHARED = CVR["shared test paths, MuJoCo"]
MJ_GEN_A = CMP["MuJoCo (MJX): RMS error per trajectory"]


def rms_all_cm(log_json):
    """RMS of the tracked point's error over every logged sample, settle time included (what the box inside
    the GIF shows), recomputed from the run's CSV."""
    df = pd.read_csv(Path(log_json).with_suffix(".csv"))
    px, py = df.x + 0.10 * np.cos(df.theta), df.y + 0.10 * np.sin(df.theta)
    return float(np.sqrt(np.mean((px - df.x_d) ** 2 + (py - df.y_d) ** 2)) * 100)


def video_base(name, label, title, aria):
    mp4, jpg = DOCS / "assets" / "video" / f"{name}.mp4", DOCS / "assets" / "video" / f"{name}.jpg"
    return dict(name=name, file=f"assets/video/{name}.mp4", poster=f"assets/video/{name}.jpg", **probe(mp4),
                poster_kb=kb(jpg), label=label, title=title, aria_label=aria)


def c(x):
    return S.fmt_cm(x)


# ------------------------------------------------------------------ real-robot videos
def real_runs(name):
    out = []
    for g in RV.CURATED[name]["gifs"]:
        i = RV.run_info(g)
        r = dict(gif=g, run_id=i["run_id"], run_log=i["log"], controller=i["controller"], label=i["label"],
                 short=i["short"], family=i["family"], path=i["path"], floor=i["floor"],
                 date=i["when"].strftime("%Y-%m-%d %H:%M"), rms_cm=round(i["rms_cm"], 4), goal=i["goal"],
                 end_reason=i["end_reason"], jitter=round(i["jitter"], 4),
                 other_runs_same_config=[dict(run_id=o["run_id"], rms_cm=o["rms_cm"], goal=o["goal"],
                                              **({"floor_uncertain": True} if o.get("floor_uncertain") else {}))
                                         for o in i["same_config"] if o["run_id"] != i["run_id"]])
        if not i["goal"]:
            r["rms_all_samples_cm"] = round(rms_all_cm(ROOT / i["log"]), 2)
        out.append(r)
    return out


def real_videos(R):
    vids = []

    # V1 + teaser
    lab8, pp, v3, v4 = R["real_star_slow_4up"]
    other_lab8 = lab8["other_runs_same_config"][0]["rms_cm"] if lab8["other_runs_same_config"] else None
    cap = (f"Real robot, slow star, flat floor, Dec 8, one run per controller (2×2: Lab 8, pure pursuit / RL + Lab 8 "
           f"v3, RL + pure pursuit v4). Lab 8 {c(lab8['rms_cm'])} and pure pursuit {c(pp['rms_cm'])}; each residual "
           f"policy cut its base controller's error by half or more here: RL + Lab 8 v3 {c(v3['rms_cm'])}, RL + pure "
           f"pursuit v4 {c(v4['rms_cm'])}. Watch RL + Lab 8 v3's small, steady zigzag on every leg: the most accurate "
           f"run here is also a chattering one (turn-command jitter {v3['jitter']:.3f} vs {lab8['jitter']:.3f} rad/s per "
           f"step for Lab 8). Single runs (Lab 8's other run on this path: {c(other_lab8)}); repeats of one "
           f"configuration differ by a median 2.6×, so this is not a ranking. {ODO}")
    for nm, sp in (("real_star_slow_4up", 1), ("real_star_slow_4up_3x", 3)):
        v = video_base(nm, REAL, "Same slow star, four controllers (real robot" + (", 3× speed)" if sp == 3 else ")"),
                       "Real-robot odometry animation: Lab 8, pure pursuit, RL + Lab 8 v3 and RL + pure pursuit v4 "
                       "on the slow star, one panel each" + (", 3 times speed" if sp == 3 else ""))
        v.update(kind="real", speed=sp, v_id="V1", runs=R["real_star_slow_4up"],
                 caption_draft=cap if sp == 1 else "Teaser, 3× speed. " + cap,
                 pairs_with=["sim_star_slow_4up"] if sp == 3 else ["sim_star_slow_4up", "real_star_slow_4up_3x"],
                 same_runs_as_deck=["real_overlay_star", "real_err_time_star"],
                 use=["results-tasks (V1, the main results video)", "sim-to-real (pair with sim_star_slow_4up)"]
                 + (["hero teaser candidate"] if sp == 3 else []))
        vids.append(v)

    a, b = R["real_star_lab8_vs_pp"]
    v = video_base("real_star_lab8_vs_pp", REAL, "Lab 8 vs pure pursuit on the half-size star at full speed (real robot)",
                   "Real-robot odometry animation: Lab 8 and pure pursuit side by side on the half-size star at full speed")
    v.update(kind="real", speed=1, v_id="V2", runs=R["real_star_lab8_vs_pp"], use=["lab8-vs-pp"],
             pairs_with=["sim_star_corner_lab8_vs_pp"],
             caption_draft=(
                 f"Real robot, half-size star at full speed, flat floor, Dec 7, one run each. Lab 8 lags at the sharp tips "
                 f"but recovers and reaches the goal ({c(a['rms_cm'])}). Our adapted pure pursuit (carrot 0.4 s ahead on a "
                 f"precomputed centre path, speed loop k_v = 4/s) falls behind at each tip, where the robot's centre has "
                 f"to reverse, swings wide on the next leg and never catches up: it did not reach the goal "
                 f"({c(b['rms_cm'])} over the path; the box inside the plot reads about {b['rms_all_samples_cm']:.0f} cm "
                 f"because it also counts the 3 s of settle time after the path ends). {ODO}"))
    vids.append(v)

    d, t = R["real_spiral_slow_tuned_vs_default"]
    v = video_base("real_spiral_slow_tuned_vs_default", REAL, "Default vs Optuna-tuned Lab 8 gains on the slow spiral (real robot)",
                   "Real-robot odometry animation: Lab 8 with default gains tracks the slow spiral smoothly; with "
                   "tuned gains it wobbles side to side")
    v.update(kind="real", speed=1, v_id="V3", runs=R["real_spiral_slow_tuned_vs_default"], use=["jitter"],
             same_runs_as_deck=["real_tuned_trace"],
             caption_draft=(
                 f"Real robot, slow spiral, flat floor, Dec 8: the same Lab 8 controller with two gain settings, one run "
                 f"each. Default gain k = 1: smooth, {c(d['rms_cm'])}, turn-command jitter {d['jitter']:.3f} rad/s per "
                 f"step. Gains tuned by Optuna in simulation (MuJoCo and a 50 ms delay model; k ≈ 8.5): the robot oscillates side "
                 f"to side around the whole spiral, {c(t['rms_cm'])}, jitter {t['jitter']:.3f}. With the robot's "
                 f"≈150 ms loop delay the high gain turns into a limit cycle; every tuned run chattered more than every "
                 f"default run (deck figure real_tuned_trace, same two runs). {ODO}"))
    vids.append(v)

    v3, v4 = R["real_star_slow_rl_v3_vs_v4"]
    v = video_base("real_star_slow_rl_v3_vs_v4", REAL, "RL + Lab 8 v3 (zigzag) vs v4 (smooth) on the slow star (real robot)",
                   "Real-robot odometry animation: residual policy v3 zigzags along every leg of the slow star, v4 "
                   "drives smoothly")
    v.update(kind="real", speed=1, v_id="V4", runs=R["real_star_slow_rl_v3_vs_v4"], use=["jitter"],
             caption_draft=(
                 f"Real robot, slow star, flat floor, Dec 8: two residual RL policies on Lab 8, one run each. v3 (Optuna "
                 f"settings, trained on fresh poses) gave the most accurate run logged ({c(v3['rms_cm'])}) but zigzags "
                 f"along every leg (jitter {v3['jitter']:.3f} rad/s per step). v4, trained on late poses like the "
                 f"robot's delayed odometry, drives as smoothly as Lab 8 (jitter {v4['jitter']:.3f}) at "
                 f"{c(v4['rms_cm'])} on this run. {ODO}"))
    vids.append(v)

    l8, rl = R["real_spiral_lab8_vs_pure_rl"]
    gap_min = (S.parse_when(rl["run_id"]) - S.parse_when(l8["run_id"])).total_seconds() / 60
    mj = MJ_GEN_A
    v = video_base("real_spiral_lab8_vs_pure_rl", REAL, "Lab 8 vs pure RL on the spiral at full speed (real robot)",
                   "Real-robot odometry animation: Lab 8 follows the spiral closely, pure RL wobbles on the inner loops "
                   "and cuts the outer loop")
    v.update(kind="real", speed=1, v_id="V5", runs=R["real_spiral_lab8_vs_pure_rl"], use=["sim-to-real"],
             pairs_with=["sim_spiral_lab8_vs_pure_rl"],
             caption_draft=(
                 f"Real robot, spiral at full speed, flat floor, Dec 6, runs about {gap_min:.0f} minutes apart. Lab 8 "
                 f"{c(l8['rms_cm'])}; pure RL, whose network outputs v and ω directly and which beat Lab 8 on this path "
                 f"in MuJoCo ({mj['pure RL']['spiral']:.2f} vs {mj['Lab 8 (k=1)']['spiral']:.2f} cm, "
                 f"results/controllers_compare.md), wobbles on the inner loops and cuts the outer loop: "
                 f"{c(rl['rms_cm'])}. One run each (Lab 8's other run on this path: "
                 f"{c(l8['other_runs_same_config'][0]['rms_cm'])}). {ODO}"))
    vids.append(v)

    lf, lu, vf, vu = R["real_spiral_slow_flat_vs_uneven"]
    v = video_base("real_spiral_slow_flat_vs_uneven", REAL, "Flat vs uneven floor on the slow spiral (real robot)",
                   "Real-robot odometry animation: Lab 8 and RL + Lab 8 v4 on the slow spiral, flat floor on the left, "
                   "uneven floor on the right")
    v.update(kind="real", speed=1, v_id="V6", runs=R["real_spiral_slow_flat_vs_uneven"], use=["results-terrain"],
             caption_draft=(
                 f"Real robot, slow spiral: Lab 8 (top) and RL + Lab 8 v4 (bottom) on the flat floor (Dec 8, left) and "
                 f"on the uneven floor (Dec 9, right). On this path the error rose "
                 f"{lu['rms_cm'] / lf['rms_cm']:.1f}× and {vu['rms_cm'] / vf['rms_cm']:.1f}× ({c(lf['rms_cm'])} → "
                 f"{c(lu['rms_cm'])}, {c(vf['rms_cm'])} → {c(vu['rms_cm'])}), yet the plot cannot show the bumps: wheel "
                 f"odometry knows nothing about tilt. Single runs on different days; over all 30 controller-path cells "
                 f"the uneven floor was worse in 20 (weak evidence), and the uneven floor was probably not the designed "
                 f"terrain course. {ODO}"))
    vids.append(v)

    (one,) = R["real_one_run"]
    oth = one["other_runs_same_config"]
    v = video_base("real_one_run", REAL, "One real run: RL + Lab 8 v4 on the slow spiral",
                   "Real-robot odometry animation of one run: residual RL on Lab 8 (v4) following the slow spiral")
    v.update(kind="real", speed=1, v_id="one run", runs=R["real_one_run"], use=["impl-system (what one run looks like)"],
             caption_draft=(
                 f"What one run looks like: the real robot on the slow spiral (flat floor, Dec 8) under residual RL on "
                 f"Lab 8, v4; {c(one['rms_cm'])} RMS, reached the goal. {LEGEND} The live_plot node drew this while the "
                 f"robot drove; the reference is anchored where the tracked point starts. {ODO}"
                 + (f" (This GIF shows the first of two runs of this configuration; the second logged "
                    f"{c(oth[0]['rms_cm'])}.)" if oth else "")))
    vids.append(v)
    return vids


# ------------------------------------------------------------------ MuJoCo videos
def render_meta(name):
    return json.loads((RENDERS / f"{name}.json").read_text())


def sim_runs(meta):
    out = []
    for r in meta["runs"]:
        nm = S.names(r["controller"])
        out.append(dict(controller=r["controller"], policy=r.get("policy"), label=nm["long"], short=nm["short"],
                        family=S.family(r["controller"]), rms_cm=r["rms_cm"], max_cm=r["max_cm"],
                        **{k: r[k] for k in ("max_in_window_cm", "t_max_in_window_s") if k in r}))
    return out


def check(runs, expected, source):
    """Compare each render's RMS with the repo's simulator table (rounded to 2 decimals there)."""
    rows = []
    for r in runs:
        e = expected[r["controller"]]
        rows.append(dict(controller=r["controller"], rendered_cm=round(r["rms_cm"], 3), repo_cm=e,
                         agrees=round(r["rms_cm"], 2) == round(e, 2)))
    return dict(source=source, rows=rows, all_agree=all(x["agrees"] for x in rows),
                note=("Renders use CPU MuJoCo (mujoco.mj_step) with the ROS node's NumPy controllers and the "
                      "benchmark error convention; the repo's tables come from MJX (GPU MuJoCo). Differences "
                      "beyond the tables' 2 decimals would show here."))


def sim_videos(real):
    real_v1 = real["real_star_slow_4up"]
    vids = []
    m = render_meta("hero_eight_lab8")
    runs = sim_runs(m)
    v = video_base("hero_eight_lab8", SIM, "Lab 8 on the figure-eight (MuJoCo, 2× speed)",
                   "MuJoCo simulation: the TurtleBot3 Burger driving the figure-eight under Lab 8")
    v.update(kind="sim", speed=m["speed"], runs=runs, use=["hero (autoplay muted loop)"],
             check=check(runs, {"lab8": MJ_SHARED["lab8"]["eight"]}, "results/classical_vs_rl.md, shared test paths, MuJoCo, eight"),
             caption_draft=(
                 f"MuJoCo simulation, 2× speed: the Lab 8 controller (gain k = 1) drives the simulated Burger around the "
                 f"figure-eight. The blue line is the tracked point 10 cm ahead of the axle on the grey reference "
                 f"({c(runs[0]['rms_cm'])} RMS in this simulation). The controller is the same NumPy code that ran on the "
                 f"real robot."))
    vids.append(v)

    m = render_meta("sim_star_slow_4up")
    runs = sim_runs(m)
    by = {r["controller"]: r for r in runs}
    rv1 = {r["controller"].replace("_v3", "_op").replace("_v4", "_smo"): r for r in real_v1}
    ratios = {k: rv1[k]["rms_cm"] / by[k]["rms_cm"] for k in by}
    v = video_base("sim_star_slow_4up", SIM, "The same four controllers on the slow star in MuJoCo (3× speed)",
                   "MuJoCo simulation: Lab 8, pure pursuit, RL + Lab 8 v3 and RL + pure pursuit v4 on the slow star, "
                   "one panel each, 3 times speed")
    v.update(kind="sim", speed=m["speed"], v_id="V7", runs=runs, pairs_with=["real_star_slow_4up_3x", "real_star_slow_4up"],
             use=["results-tasks (next to V1)", "sim-to-real"],
             check=check(runs, {k: MJ_SLOW[k]["star_slow"] for k in by},
                         "results/classical_vs_rl.md, slow paths, MuJoCo, star_slow"),
             real_like_cm={k: RL_SLOW[k]["star_slow"] for k in by},
             real_robot_cm={k: rv1[k]["rms_cm"] for k in by},
             caption_draft=(
                 f"MuJoCo simulation of the four controllers in the real-robot video, same slow star, same panel layout, "
                 f"3× speed. In the training simulator RL + Lab 8 v3 is almost perfect ({c(by['rl_lab8_op']['rms_cm'])}) "
                 f"and pure pursuit is the worst ({c(by['pp']['rms_cm'])}, max {c(by['pp']['max_cm'])}); Lab 8 {c(by['lab8']['rms_cm'])}, RL + pure pursuit v4 {c(by['rl_pp_smo']['rms_cm'])}. On the "
                 f"robot the same four logged {c(rv1['lab8']['rms_cm'])}, {c(rv1['pp']['rms_cm'])}, "
                 f"{c(rv1['rl_lab8_op']['rms_cm'])} and {c(rv1['rl_pp_smo']['rms_cm'])}: "
                 f"{min(ratios.values()):.1f}× (pure pursuit) to {max(ratios.values()):.0f}× (RL + Lab 8 v3) worse. "
                 f"The team's real-like model (one step of delay, 0.18 s wheel lag, 0.19 m/s wheel cap) predicts "
                 f"{', '.join(c(RL_SLOW[k]['star_slow']) for k in ('lab8', 'pp', 'rl_lab8_op', 'rl_pp_smo'))} "
                 f"(results/classical_vs_rl.md), much closer. One path and one real run each: see the results tables "
                 f"for the full picture."))
    vids.append(v)

    m = render_meta("sim_star_corner_lab8_vs_pp")
    runs = sim_runs(m)
    by = {r["controller"]: r for r in runs}
    v = video_base("sim_star_corner_lab8_vs_pp", SIM,
                   "One star tip, close up: why pure pursuit falls behind (MuJoCo, slowed to 0.5×)",
                   "MuJoCo simulation, close-up of one tip of the half-size star: Lab 8 on the left stays on the "
                   "reference, pure pursuit on the right falls behind and swings wide")
    v.update(kind="sim", speed=m["speed"], window_s=m["window_s"], runs=runs, use=["lab8-vs-pp"],
             pairs_with=["real_star_lab8_vs_pp"],
             check=check(runs, {k: MJ_SHARED[k]["star"] for k in by}, "results/classical_vs_rl.md, shared test paths, MuJoCo, star"),
             caption_draft=(
                 f"MuJoCo simulation, half-size star at full speed, close-up of one tip ({m['window_s'][0]:.0f}–"
                 f"{m['window_s'][1]:.0f} s of the run), slowed to 0.5×. At the tip the reference point stops and turns "
                 f"back, so the robot's centre has to reverse. Lab 8 feeds the reference velocity forward and steers the "
                 f"tracked point directly: its error peaks at {c(by['lab8']['max_in_window_cm'])}. Our pure pursuit steers "
                 f"the centre toward a carrot on the centre path with ω = vκ, so it cannot turn while v passes through "
                 f"zero; it falls behind schedule and then swings wide on the next leg: "
                 f"{c(by['pp']['max_in_window_cm'])} at {by['pp']['t_max_in_window_s']:.2f} s, the largest error of "
                 f"its whole run (whole-path RMS {c(by['pp']['rms_cm'])} vs {c(by['lab8']['rms_cm'])} for Lab 8). The "
                 f"black line joins the tracked point to where it should be now."))
    vids.append(v)

    m = render_meta("sim_spiral_lab8_vs_pure_rl")
    runs = sim_runs(m)
    by = {r["controller"]: r for r in runs}
    rl8, rrl = real["real_spiral_lab8_vs_pure_rl"]
    v = video_base("sim_spiral_lab8_vs_pure_rl", SIM, "Lab 8 vs pure RL on the spiral in MuJoCo",
                   "MuJoCo simulation: Lab 8 and pure RL both follow the spiral almost perfectly")
    v.update(kind="sim", speed=m["speed"], runs=runs, pairs_with=["real_spiral_lab8_vs_pure_rl"], use=["sim-to-real"],
             check=check(runs, {"lab8": MJ_GEN_A["Lab 8 (k=1)"]["spiral"], "rl": MJ_GEN_A["pure RL"]["spiral"]},
                         "results/controllers_compare.md, MuJoCo (MJX), spiral"),
             caption_draft=(
                 f"MuJoCo simulation of the same pair on the same spiral, real time. Both follow the path almost "
                 f"perfectly and pure RL is the better one ({c(by['rl']['rms_cm'])} vs {c(by['lab8']['rms_cm'])}). On "
                 f"the robot the order reversed ({c(rrl['rms_cm'])} vs {c(rl8['rms_cm'])}, the real-robot video). In the "
                 f"team's words, pure RL \"overfits MuJoCo's motor response and has almost no tolerance for delay\" "
                 f"(README.md, Gazebo test)."))
    vids.append(v)
    return vids


# ------------------------------------------------------------------ deck figures
STALE = {
    "real_slow_flat": ("The Lab 8 median in the takeaway (1.67 cm) includes three sine_slow runs of uncertain floor "
                       "(fig_real.py:42-47); without them it is 1.36 cm (docs/data/real_slow_flat.csv). The figure marks those "
                       "runs. Quote the site's canonical value from website/data/numbers.md."),
    "real_scorecard": ("Pools flat and uneven runs and keeps the three uncertain-floor Lab 8 sine runs; the site's "
                       "results tables split by floor, so medians differ (e.g. Lab 8 flat without those runs: 1.36 cm, "
                       "docs/data/real_slow_flat.csv). Quote the site's canonical values from website/data/numbers.md."),
    "real_transfer": ("The Spearman values on the figure (0.55 real-like, 0.15 MuJoCo) use the rounded "
                      "results/classical_vs_rl.md values and a slightly different run set; the site's analysis gives "
                      "0.55 and 0.12 (docs/data/sim_rank.csv; canonical: website/data/numbers.md)."),
}
NOTES = {
    "explain_pure_pursuit": ("Its 0.43 / 5.35 cm are ideal-unicycle numbers (LAB_GUIDE.md:266-267 calls them MuJoCo); "
                             "MuJoCo gives 0.73 / 5.33 cm, as the note on the figure says."),
    "sim_mujoco_bench": "v1 policies and the full-size star (2.7 × 1.8 m), not the half star driven on the robot.",
    "deck_cover_eight_on_dark": "Transparent; made for dark backgrounds only (white band and dot).",
    "deck_cover_eight_on_light": "Transparent; for light backgrounds only.",
}


def deck():
    sizes = {r["name"]: r for r in json.loads((RENDERS / "deck_sizes.json").read_text())}
    man = {}
    for f in sorted((ROOT / "presentation" / "out").glob("*_manifest.json")):
        d = json.loads(f.read_text())
        for e in (d["figures"] if isinstance(d, dict) else d):
            man[Path(e["file"]).stem] = dict(e, manifest=str(f.relative_to(ROOT)))
    out = []
    for name, sz in sizes.items():
        e = man[name]
        assert (DOCS / sz["file"]).exists()
        r = dict(name=name, file=sz["file"], width=sz["width"], height=sz["height"], size_kb=kb(DOCS / sz["file"]),
                 css_width=sz["width"] // 2, css_height=sz["height"] // 2, transparent=sz["transparent"],
                 encoding=sz["encoding"], source=sz["source"], source_px=sz["source_px"],
                 slot_slide_px=e.get("size_px"), shows=e.get("shows"), takeaway=e.get("takeaway"),
                 key_numbers=e.get("key_numbers"), caveats=e.get("caveats"), slide_use=e.get("slide_use"),
                 manifest=e["manifest"])
        if name in STALE:
            r["stale_note"] = STALE[name]
        if name in NOTES:
            r["note"] = NOTES[name]
        out.append(r)
    return out


# ------------------------------------------------------------------ 3D, CAD, images
def models_cad():
    co = json.loads((RENDERS / "course2.json").read_text())
    burger = DOCS / "assets" / "model" / "burger.glb"
    import trimesh
    tri = sum(len(g.faces) for g in trimesh.load(burger, force="scene").geometry.values())
    models = [
        dict(name="burger", file="assets/model/burger.glb", size_kb=kb(burger), triangles=int(tri),
             what="TurtleBot3 Burger, visual meshes of the simulator model sim/tb3sim/burger.xml (ROBOTIS "
                  "turtlebot3_description meshes, Apache-2.0), placed as in the MJCF, simplified from 154,434 triangles",
             made_by="website/media/export_burger_glb.py",
             viewer='<div class="viewer" data-model="assets/model/burger.glb" data-label="3D model of the TurtleBot3 '
                    'Burger (ROBOTIS meshes, as placed in the team\'s MuJoCo model)"><p class="viewer-status">Loading 3D '
                    'model…</p></div>',
             notes="Stock robot: no part was designed or built by the team. Colours from the MJCF materials (black "
                   "plates and tyres, grey lidar), converted to linear for glTF; the physics model itself uses simple "
                   "shapes (box chassis, sphere wheels and caster)."),
        dict(name="course2", file=co["glb"]["file"], size_kb=co["glb"]["size_kb"], triangles=co["glb"]["triangles"],
             extent_m=co["glb"]["extent_m"], max_vertical_error_mm=co["glb"]["max_vertical_error_mm"],
             what="Terrain course2 at real scale: 2.5 × 2.5 m, 10 × 10 tiles of 250 mm, smooth bumps up to 95 mm on a "
                  "2 mm base plate (97 mm above the floor), from courses/course2.npz. Texture: height (light to mid "
                  "blue), 10 mm contours, the tile grid",
             made_by="website/media/course_assets.py",
             viewer='<div class="viewer" data-model="assets/model/course2.glb" data-floor="none" data-view="top" '
                    'data-label="3D model of the terrain course2 design at real scale, 2.5 by 2.5 m, bumps up to '
                    '97 mm"><p class="viewer-status">Loading 3D model…</p></div>',
             notes="A design: nothing in the repo shows it was printed or driven on. At real scale the bumps are low "
                   "(97 mm over 2.5 m), so use data-view=\"top\" and say so in the caption; the colours carry the "
                   "height. Decimated from 500,000 to about 60,000 triangles (max vertical deviation from the design "
                   f"{co['glb']['max_vertical_error_mm']:.2f} mm)."),
    ]
    cad = [
        dict(name="tile_r7_c5", file=co["tile"]["file"], size_kb=co["tile"]["size_kb"], triangles=co["tile"]["triangles"],
             what=f"STL of tile r7c5 of course2, the tile holding the {co['peak_mm']:.0f} mm peak (x {co['tile']['x_m'][0]}–"
                  f"{co['tile']['x_m'][1]} m, y {co['tile']['y_m'][0]}–{co['tile']['y_m'][1]} m), watertight, millimetres",
             made_by="the team's sim/tb3sim/terrain.py (tile_mesh + _write_stl, exactly what export-tiles writes), "
                     "called from website/media/course_assets.py",
             regenerate_all="cd sim && python -m tb3sim.terrain export-tiles course2 --out <folder>  (100 STL tiles of "
                            "about 508 KB each, ~50 MB, plus layout.png and README.txt)"),
        dict(name="course2_npz", file=co["design_file"]["file"], size_kb=co["design_file"]["size_kb"],
             what="the design file itself (byte copy of courses/course2.npz): height map h (501 × 501, 5 mm grid, m, "
                  "without the 2 mm base), tile size, base, start pose of each path, generator settings",
             made_by="sim/tb3sim/terrain.py make_course (Dec 5)"),
        dict(name="course2_layout", file=co["layout"]["file"], size_kb=co["layout"]["size_kb"],
             shown_file=co["layout"].get("webp"), shown_kb=co["layout"].get("webp_kb"),
             width=co["layout"]["width"], height=co["layout"]["height"],
             css_width=co["layout"]["width"] // 2, css_height=co["layout"]["height"] // 2,
             what="tile map r<row>c<col> (row 0 = lowest y, as the STL names), height colours with 10 mm contours, "
                  "the peak, and the robot start pose of each shared path, redrawn in the deck style from the same "
                  "data as the team's export-tiles layout.png",
             made_by="website/media/course_assets.py",
             alt="Top view of the 2.5 by 2.5 metre terrain course design split into 10 by 10 numbered tiles, with "
                 "height colours, contour lines, the 97 mm peak in tile r7c5 and arrows for the robot start poses",
             note="The star start was placed for the full-size star; the star path was halved on Dec 6, after the "
                  "course was designed."),
    ]
    img = [dict(name="social", file="assets/img/social.png", width=1200, height=630,
                size_kb=kb(DOCS / "assets" / "img" / "social.png"),
                what="og:image (website/templates/page.html): a frame of hero_eight_lab8 labelled 'MuJoCo simulation' "
                     "next to the site title, on the deck ink colour", made_by="website/media/social_image.py")]
    return models, cad, img


def main():
    R = {n: real_runs(n) for n in RV.CURATED}
    rv = real_videos(R)
    sv = sim_videos(R)
    order = ["hero_eight_lab8", "real_star_slow_4up", "real_star_slow_4up_3x", "sim_star_slow_4up", "real_star_lab8_vs_pp",
             "sim_star_corner_lab8_vs_pp", "real_spiral_slow_tuned_vs_default", "real_star_slow_rl_v3_vs_v4",
             "real_spiral_lab8_vs_pure_rl", "sim_spiral_lab8_vs_pure_rl", "real_spiral_slow_flat_vs_uneven", "real_one_run"]
    allv = {v["name"]: v for v in rv + sv}
    videos = [allv[n] for n in order]
    models, cad, images = models_cad()
    rvj = json.loads((ROOT / "website" / "data" / "run_videos.json").read_text())
    doc = dict(
        about=("Media manifest of the site (made by website/media/make_media_json.py). Sizes are measured from the "
               "files in docs/. Real-robot videos are the team's live_plot animations of logged wheel odometry (not "
               "camera video): label them 'Real robot · odometry animation'. MuJoCo videos are simulations: label them "
               "'MuJoCo simulation'. Run numbers come from the run logs (RMS = offset_point_rms_err_cm, the tracked "
               "point 0.10 m ahead of the axle, t <= path duration; jitter = mean |change of the turn command| per "
               "50 ms step over the path, from the run's CSV) or from the renders. caption_draft is a starting point "
               "for writers; numbers there are read from those sources at build time."),
        embed=('<figure class="fig"><span class="media-label">LABEL</span><video controls muted playsinline '
               'preload="none" poster="POSTER" width="W" height="H" aria-label="ARIA"><source src="FILE" '
               'type="video/mp4"></video><figcaption>…</figcaption></figure>'),
        videos=videos,
        run_replays=dict(file="website/data/run_videos.json", count=len(rvj["replays"]),
                         folder="assets/runs/<folder>/<gif stem>.mp4|.jpg",
                         total_kb=round(rvj["total_mp4_kb"] + rvj["total_poster_kb"], 1)),
        deck=deck(), models=models, cad=cad, images=images)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print(f"{OUT.relative_to(ROOT)}: {len(videos)} videos, {len(doc['deck'])} deck figures, {len(models)} models, "
          f"{len(cad)} CAD files, {len(images)} images")
    for v in videos:
        chk = v.get("check")
        print(f"  {v['name']:34s} {v['width']}x{v['height']} {v['duration_s']:5.1f} s {v['size_kb']:6.0f} KB"
              + (f"  check vs repo: {'OK' if chk['all_agree'] else 'DIFFERS'} "
                 + ", ".join(f"{r['controller']} {r['rendered_cm']}/{r['repo_cm']}" for r in chk["rows"]) if chk else ""))


if __name__ == "__main__":
    main()
