"""Write the "Every run" page: website/pages/runs.html (website/build.py renders it to docs/runs/index.html).

    .venv-sim/bin/python -B website/runs_page.py      (any Python 3.9+; Pillow, if installed, makes the thumbnails)

Inputs (both made by other scripts of this website; nothing in our folders is read here):
  docs/data/runs.csv            one row per logged run (website/analysis/01_run_metrics.py, 14_policy_replay.py)
  website/data/run_videos.json  the MP4 replay of each run GIF and the run it shows (website/media/make_media_json.py)

Every number on the page is read from those two files at build time; the hand-written text below
(GROUP_NOTES, the intro) only says what was driven and how runs were scored. Re-run this script
after either input changes, then website/build.py.

The runs are grouped by what was driven (slow or full-speed paths, flat or uneven floor) for the ten
compared controllers; the earlier policy versions, pure RL and the Gazebo runs are listed in a last
group. Within a group the runs keep their logged order, but no dates or times are shown.

The small image in each "Replay" link is a 72 x 84 px copy of the replay's poster, written next to it
(docs/assets/runs/.../<name>_t.jpg; the 480 px poster stays for the player). Without Pillow the links
use the poster itself.
"""
import csv
import html
import json
import statistics
from collections import defaultdict
from pathlib import Path

try:
    from PIL import Image
except ImportError:          # without Pillow the replay links show the full poster
    Image = None

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
RUNS_CSV = ROOT / "docs" / "data" / "runs.csv"
VIDEOS = WEB / "data" / "run_videos.json"
OUT = WEB / "pages" / "runs.html"

DASH, MINUS, TIMES = "\u2013", "\u2212", "\u00d7"

# the ten compared controllers (website/analysis/common.py TEN)
TEN = ["lab8", "lab8_tuned", "pp", "pp_tuned", "rl_lab8_dec9", "rl_lab8_op", "rl_lab8_smo", "rl_pp_dec9",
       "rl_pp_op", "rl_pp_smo"]
GROUPS = ["slow-flat", "slow-uneven", "full-flat", "other"]
GROUP_TITLE = {
    "slow-flat": "Slow paths · flat floor",
    "slow-uneven": "Slow paths · shower mats",
    "full-flat": "Full-speed paths · flat floor",
    "other": "Other runs: earlier policy versions, pure RL and Gazebo (not in the comparison)",
}
# What was driven and why (facts from the run logs and the git history).
GROUP_NOTES = {
    "slow-flat": "The slow paths, re-timed so that no wheel needs more than 0.17 m/s, on the flat lab floor. "
                 "The results table is built from these runs. Three Lab 8 sine runs have an uncertain floor "
                 "(“flat?”) and are left out of every floor statistic.",
    "slow-uneven": "The same slow paths on our uneven terrain, three textured shower mats taped to the lab carpet, with the "
                   "flat-floor controllers unchanged and the IMU logged. One Lab 8 run was filed with the full-speed "
                   "logs; its IMU record shows it was on this floor.",
    "full-flat": "The five paths at full speed, where the wheels' ≈0.19 m/s limit dominates the error. Both "
                 "full-size star runs missed the goal: the star did not fit the lab floor and was then halved. "
                 "Most misses on the half-size and rounded star were runs of pure pursuit or RL on pure pursuit.",
    "other": "Runs of controllers that the comparison leaves out: pure RL (the network outputs speed and turn "
             "rate directly), the first residual policies (later replaced by rl_lab8 and rl_pp under the same "
             "file names), the narrow-band rl_lab8_v2, and our ROS 2 node in Gazebo Classic 11 (five controllers "
             "on four paths, one run each; the star is the full-size one). Gazebo logs two rows per 0.1 s of "
             "simulated time, so its jitter is given per 0.1 s.",
}
PATH = {"eight": "figure-eight", "sine": "sine", "spiral": "spiral", "star": "half-size star",
        "star_full": "full-size star", "star_round": "rounded star"}
# names as in our repository (README.md, policies/*.npz) = website/analysis/common.py SHORT / LONG
SHORT = {"lab8": "lab8", "lab8_tuned": "lab8_tuned", "pp": "pp", "pp_tuned": "pp_tuned", "rl_pure": "rl_pure",
         "rl_lab8_v1": "rl_lab8 (first version)", "rl_lab8_dec9": "rl_lab8", "rl_lab8_v2": "rl_lab8_v2",
         "rl_lab8_op": "rl_lab8_op", "rl_lab8_smo": "rl_lab8_smo", "rl_pp_v1": "rl_pp (first version)",
         "rl_pp_dec9": "rl_pp", "rl_pp_op": "rl_pp_op", "rl_pp_smo": "rl_pp_smo"}
LONG = {"lab8": "Lab 8 point-offset controller, gain k = 1", "lab8_tuned": "Lab 8 with Optuna-tuned gains",
        "pp": "Pure pursuit, adapted to timed paths", "pp_tuned": "Pure pursuit with Optuna-tuned settings",
        "rl_pure": "Pure RL (network outputs v and ω directly; not part of the comparison)",
        "rl_lab8_v1": "Residual RL on Lab 8, first version (replaced by rl_lab8; not part of the comparison)",
        "rl_lab8_dec9": "Residual RL on Lab 8, hand-set band ±0.05 m/s / ±0.5 rad/s",
        "rl_lab8_v2": "Residual RL on Lab 8, narrow band (not part of the comparison)",
        "rl_lab8_op": "Residual RL on Lab 8, settings chosen by Optuna",
        "rl_lab8_smo": "Residual RL on Lab 8, trained on late poses (smooth)",
        "rl_pp_v1": "Residual RL on pure pursuit, first version (replaced by rl_pp; not part of the comparison)",
        "rl_pp_dec9": "Residual RL on pure pursuit, hand-set band ±0.05 m/s / ±0.5 rad/s",
        "rl_pp_op": "Residual RL on pure pursuit, settings chosen by Optuna",
        "rl_pp_smo": "Residual RL on pure pursuit, trained on late poses (smooth)"}


def esc(s):
    return html.escape(str(s), quote=True)


def cm(x):
    """website number style: 2 decimals, 1 decimal at >= 10 cm"""
    return f"{x:.1f}" if abs(x) >= 9.995 else f"{x:.2f}"


def sentence(s):
    return s[:1].upper() + s[1:]


def group_of(r):
    if r["env"] != "real" or r["controller_key"] not in TEN:
        return "other"
    if r["speed"] == "slow":
        return "slow-uneven" if r["floor"] == "uneven" else "slow-flat"
    return "full-flat"


def load():
    with open(RUNS_CSV, newline="") as f:
        runs = list(csv.DictReader(f))
    for r in runs:
        r["rms"] = float(r["rms_cm"])
        r["goal"] = r["reached_goal"] == "True"
        r["name"] = SHORT.get(r["controller_key"], r["controller_key"])
    vids = json.loads(VIDEOS.read_text())["replays"]
    return runs, {v["run_id"]: v for v in vids}


def notes_for(r, vid, shown_by):
    notes = []
    if r["floor"] == "flat-uncertain":
        notes.append("floor uncertain (committed with a later-deleted uneven-floor session), so left out of "
                     "every floor statistic")
    if r["folder"] == "runs/real" and r["floor"] == "uneven":
        notes.append("filed with the full-speed logs; uneven floor by its IMU record")
    if r["odom_longest_freeze_s"] and float(r["odom_longest_freeze_s"]) >= 5:
        notes.append(f"odometry froze for {float(r['odom_longest_freeze_s']):.1f} s while the robot was told to move")
    if vid and vid.get("flag") == "mislabeled_gif":
        notes.append("the GIF file of this replay is named eight_lab8, but it shows this pure-RL run")
    if vid and not vid.get("shown_is_last", True):
        notes.append("unlike the other GIFs, this one shows the first of two runs")
    if not vid and r["run_id"] in shown_by:
        other = shown_by[r["run_id"]]
        if other.get("flag") == "mislabeled_gif":
            notes.append("no replay: the only GIF of these runs (file named eight_lab8) shows another run of this "
                         "configuration, listed with its replay")
        else:
            notes.append("no replay: the GIF of the same name shows another run of this configuration, listed "
                         "with its replay")
    return notes


def thumb(vid):
    """Path (relative to docs/) of a 72 x 84 px copy of the replay's poster, for the 36 x 42 px link image: the
    480 px poster weighs about 30 KB, the copy about 2 KB. Written next to the poster when missing or older."""
    if vid.get("thumb"):
        return vid["thumb"]
    rel = Path(vid["poster"])
    src, out = ROOT / "docs" / rel, rel.with_name(rel.stem + "_t.jpg")
    dst = ROOT / "docs" / out
    if Image is None or not src.exists():
        return vid["poster"]
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        with Image.open(src) as im:
            im.convert("RGB").resize((72, 84), Image.LANCZOS).save(dst, quality=80)
    return out.as_posix()


def replay_cell(r, vid):
    if not vid:
        return '<td class="muted">' + DASH + "</td>"
    path = PATH[r["path"].replace("_slow", "")] + (", slow" if r["speed"] == "slow" else "")
    title = (f"{r['name']} · {path} · {r['floor']} floor · logged RMS "
             f"{cm(r['rms'])} cm · {'reached the goal' if r['goal'] else 'missed the goal'}")
    aria = f"Replay (odometry animation): {r['name']}, {path}"
    return (f'<td class="runs-rp"><a class="runs-replay" href="{{{{root}}}}{esc(vid["video"])}" '
            f'data-poster="{{{{root}}}}{esc(vid["poster"])}" data-title="{esc(title)}" aria-label="{esc(aria)}">'
            f'<img src="{{{{root}}}}{esc(thumb(vid))}" width="36" height="42" alt="" loading="lazy" '
            f'decoding="async"><span>Replay</span></a></td>')


def row(i, r, vid, shown_by, best_id):
    notes = notes_for(r, vid, shown_by)
    if r["run_id"] == best_id:
        notes.insert(0, "lowest error of any real run")
    gazebo = r["env"] == "gazebo"
    if gazebo:
        notes.insert(0, "Gazebo; jitter per 0.1 s")
    floor = {"flat": "flat", "uneven": "uneven", "flat-uncertain": "flat?", "sim": "simulated"}[r["floor"]]
    jit = r["jitter_per_0p1s_rad_s"] if gazebo else r["jitter_rad_s_per_step"]
    cells = [
        f"<td>{i}</td>",
        f'<td class="l">{esc(PATH[r["path"].replace("_slow", "")])}</td>',
        f'<td class="l">{"slow" if r["speed"] == "slow" else "full"}</td>',
        f'<td class="l">{floor}</td>',
        f'<td class="l"><span title="{esc(LONG[r["controller_key"]])}"><code>{esc(r["name"])}</code></span></td>',
        f"<td>{cm(r['rms'])}</td>",
        f'<td class="l">{"reached" if r["goal"] else "<b>missed</b>"}</td>',
        f"<td>{float(jit):.3f}</td>",
        replay_cell(r, vid),
        f'<td class="l wrap-cell runs-note">{esc(sentence("; ".join(notes)))}</td>',
    ]
    return f'<tr id="run-{esc(r["run_id"])}">' + "".join(cells) + "</tr>"


def group_block(name, rs, vids, shown_by, best_id):
    # logged order within the group (real runs first, then Gazebo), but no times on the page
    rs = sorted(rs, key=lambda r: (r["env"] != "real", r["start_time"], r["path"], r["controller_key"]))
    n, goals = len(rs), sum(r["goal"] for r in rs)
    med = statistics.median(r["rms"] for r in rs)
    nrep = sum(r["run_id"] in vids for r in rs)
    paths = sorted({PATH[r["path"].replace("_slow", "")] for r in rs})
    ctrls = []
    for r in rs:
        if r["name"] not in ctrls:
            ctrls.append(r["name"])
    meta = (f"{n} runs · {goals} reached the goal · median {cm(med)} cm"
            + (f" · {nrep} {'replay' if nrep == 1 else 'replays'}" if nrep else ""))
    jhead = "Turn jitter (rad/s per step)"
    head = ["#", "Path", "Speed", "Floor", "Controller", "RMS error (cm)", "Goal", jhead, "Replay", "Note"]
    ths = "".join(f'<th scope="col"{" class=l" if h not in ("#", "RMS error (cm)", jhead) else ""}>{h}</th>'
                  for h in head)
    body = "\n".join(row(i, r, vids.get(r["run_id"]), shown_by, best_id) for i, r in enumerate(rs, 1))
    cap = (f"<b>{esc(GROUP_TITLE[name])}.</b> Paths: {esc(', '.join(paths))}. "
           f"Controllers: {esc(', '.join(ctrls))}. {esc(GROUP_NOTES[name])}")
    return f"""<details class="more runs-session" id="runs-{name}">
<summary><span class="runs-s-title">{esc(GROUP_TITLE[name])}</span> <span class="runs-s-meta">{meta}</span></summary>
<div class="table-wrap"><table class="stack runs-table"><caption>{cap}</caption>
<thead><tr>{ths}</tr></thead>
<tbody>
{body}
</tbody></table></div>
</details>"""


def main():
    runs, vids = load()
    shown_by = {}
    for v in vids.values():
        for o in v["same_config_runs"]:
            if o["run_id"] != v["run_id"]:
                shown_by[o["run_id"]] = v
    real = [r for r in runs if r["env"] == "real"]
    gz = [r for r in runs if r["env"] == "gazebo"]
    best = min(real, key=lambda r: r["rms"])
    by = defaultdict(list)
    for r in runs:
        by[group_of(r)].append(r)
    assert set(by) == set(GROUPS), set(by) ^ set(GROUPS)
    assert all(v["run_id"] in {r["run_id"] for r in runs} for v in vids.values())
    ten = [r for r in real if r["controller_key"] in TEN]
    n_unc = sum(r["floor"] == "flat-uncertain" for r in real)
    goals = sum(r["goal"] for r in real)
    minutes = sum(float(r["duration_s"]) for r in real) / 60
    n_rep = sum(r["run_id"] in vids for r in real)
    stats = [(f"{len(real)}", f"real-robot runs, {minutes:.0f} min of driving"),
             (f"{len(ten)}", "of them by the ten compared controllers"),
             (f"{goals} of {len(real)}", "reached the goal"),
             (f"{n_rep}", "runs with a replay")]
    stats_html = "".join(f'<div class="stat"><b>{a}</b><span>{esc(b)}</span></div>' for a, b in stats)
    groups_html = "\n".join(group_block(g, by[g], vids, shown_by, best["run_id"]) for g in GROUPS)

    page = f"""<!-- title: Every run -->
<!-- description: Every logged run of the TurtleBot3 tracking project: all {len(real)} real-robot runs and the {len(gz)} Gazebo runs, grouped by what was driven, with the replay (an animation of the logged odometry, not camera video) of each run that has one. -->
<!-- generated by website/runs_page.py from docs/data/runs.csv and website/data/run_videos.json; edit the script, not this file -->
<section class="band runs-page" aria-labelledby="runs-h"><div class="wrap">
<p class="kicker"><a href="{{{{root}}}}results.html">Results</a> · every run</p>
<h1 id="runs-h">Every logged run</h1>
<p class="lede">We logged {len(real)} runs on the real robot and {len(gz)} in Gazebo. We used these runs to build our results tables.
Here we list them by what was driven, with replays where available.</p>
<div class="stats runs-stats">{stats_html}</div>

<div class="cols two runs-intro">
<div class="prose">
<h2 class="sub" id="scoring">How each run was scored</h2>
<ul>
<li><b>RMS error</b>: the distance between the tracked point, 10 cm ahead of the wheel axle, and the
reference point for the same moment, as a root mean square over the path's duration, in cm. These are the
values the node logged. On the robot they come from its own wheel odometry: there is no ground truth, so
wheel slip and drift do not show.</li>
<li><b>Goal</b>: “reached” if the error was below 5 cm after the path ended; otherwise the run ended
“settle time over” 3 s later (“missed”). Reaching the goal is not the same as being accurate.</li>
<li><b>Turn jitter</b>: the mean change of the turn-rate command between consecutive 50 ms commands, in rad/s
per step. On the slow paths the chattering controllers' medians are 0.098 or more, the smooth ones' 0.045 or
less (see <a href="{{{{root}}}}results.html#jitter">why it jittered</a>).</li>
<li><b>Floor</b>: flat (the lab floor), uneven, or “flat?” for {n_unc} Lab 8 runs whose floor is
uncertain.</li>
<li><b>Controller names</b> are those of our repository: <code>lab8</code> and <code>pp</code> (Lab 8 and pure
pursuit), <code>lab8_tuned</code> and <code>pp_tuned</code> (gains tuned by Optuna in simulation),
<code>rl_lab8</code> and <code>rl_pp</code> (residual RL with a hand-set band), <code>rl_*_op</code> (settings
chosen by Optuna) and <code>rl_*_smo</code> (trained on late poses, smooth). The last group also lists
<code>rl_pure</code>, the first residual policies and <code>rl_lab8_v2</code>, which the comparison leaves out.
Hover a name for its full form.</li>
</ul>
</div>
<div class="prose">
<h2 class="sub" id="replays">What the replays are</h2>
<ul>
<li>Each replay is our live-plot GIF of the run, converted to MP4: an <b>animated plot of the robot's
logged wheel odometry</b> over the reference, drawn while the robot drove. It is not camera video. Grey
dashed: reference; red: tracked point; faint blue: robot centre; blue disc: the robot; black ring: where the
point should be at that moment. The strip above the plot gives the logged RMS error.</li>
<li>The GIF file names carry no time, so a repeat overwrote the earlier GIF: each GIF shows the
<b>last run of its name</b>, with one exception (the first of two <code>rl_lab8_smo</code> runs on the slow
spiral). {n_rep} of the {len(real)} real runs have a replay; the earliest runs (before the tool existed) and
the Gazebo runs have none.</li>
<li>One GIF is misnamed: <code>runs/real/eight_lab8.gif</code> shows a pure-RL run and is listed under
that run.</li>
<li>The box inside the plot also counts the settling time after the path ends, so its RMS can differ from
the logged one, most for runs that missed the goal.</li>
</ul>
</div>
</div>

<p class="runs-data">Every column of these tables, and more per run (maximum and final error, distance,
time at the speed limit, odometry stalls, the policy file), is in <a href="{{{{root}}}}data/runs.csv">data/runs.csv</a>;
the columns are defined on the <a href="{{{{root}}}}data/index.html#csv-runs">data page</a>. Not listed here:
20 Lab 8 runs on an uneven floor, which were committed and then deleted from the
repository with no reason recorded, and any run deleted before it was committed (the lab guide
allowed deleting bad runs).</p>

<h2 class="sub" id="sessions">The runs</h2>
<p class="runs-tools" hidden><button type="button" data-runs="open">Open all groups</button>
<button type="button" data-runs="close">Close all</button></p>
{groups_html}
</div></section>

<dialog class="runs-player" id="runs-player" aria-label="Run replay">
<div class="runs-player-box">
<p class="runs-player-head"><span class="media-label">Real robot · odometry animation (not camera video)</span>
<button type="button" data-close-player>Close</button></p>
<div class="runs-player-video"></div>
<p class="runs-player-cap" id="runs-player-cap"></p>
</div>
</dialog>
<script>
// Play a replay in one shared player instead of opening the MP4 (the link still works without script).
{{
  const dlg = document.getElementById('runs-player');
  const cap = dlg.querySelector('.runs-player-cap');
  // the player's <video> is made here, so the page holds no video element until a replay is opened
  const vid = document.createElement('video');
  Object.assign(vid, {{ controls: true, muted: true, playsInline: true, preload: 'none', width: 576, height: 680 }});
  vid.setAttribute('aria-describedby', 'runs-player-cap');
  if (dlg.showModal) {{
    dlg.querySelector('.runs-player-video').append(vid);
    for (const a of document.querySelectorAll('a.runs-replay')) {{
      a.addEventListener('click', (e) => {{
        e.preventDefault();
        vid.poster = a.dataset.poster;
        vid.src = a.href;
        vid.setAttribute('aria-label', a.getAttribute('aria-label'));
        cap.textContent = a.dataset.title;
        dlg.showModal();
        vid.play().catch(() => {{}});
      }});
    }}
    const stop = () => {{ vid.pause(); vid.removeAttribute('src'); vid.load(); }};
    dlg.addEventListener('close', stop);
    dlg.addEventListener('click', (e) => {{ if (e.target === dlg || e.target.hasAttribute('data-close-player')) dlg.close(); }});
  }}
  const all = [...document.querySelectorAll('details.runs-session')];
  const tools = document.querySelector('.runs-tools');
  tools.hidden = false;
  tools.addEventListener('click', (e) => {{
    const b = e.target.closest('button');
    if (b) for (const d of all) d.open = b.dataset.runs === 'open';
  }});
  const open = () => {{
    const t = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1)));
    const d = t && t.closest('details.runs-session');
    if (d) {{ d.open = true; t.scrollIntoView(); }}
  }};
  window.addEventListener('hashchange', open);
  open();
}}
</script>
"""
    OUT.write_text(page)
    print(f"{OUT.relative_to(ROOT)}: {len(runs)} runs in {len(GROUPS)} groups, {len(vids)} replays, "
          f"{len(page) // 1024} KB")


if __name__ == "__main__":
    main()
