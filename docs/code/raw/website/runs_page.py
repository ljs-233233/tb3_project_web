"""Write the "Every run" page: website/pages/runs.html (website/build.py renders it to docs/runs/index.html).

    .venv-sim/bin/python -B website/runs_page.py      (any Python 3.9+; Pillow, if installed, makes the thumbnails)

Inputs (both made by other scripts of this website; nothing in the team's folders is read here):
  docs/data/runs.csv            one row per logged run (website/analysis/01_run_metrics.py, 14_policy_replay.py)
  website/data/run_videos.json  the MP4 replay of each run GIF and the run it shows (website/media/make_media_json.py)

Every number on the page is read from those two files at build time; the hand-written text below
(SESSION_NOTES, the intro) only says what was driven and how runs were scored. Re-run this script
after either input changes, then website/build.py.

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

SESSIONS = ["Nov 19", "Nov 23", "Nov 24", "Dec 6", "Dec 7", "Dec 8 nominal", "Dec 8 slow", "Dec 9 flat",
            "Dec 9 uneven", "Gazebo Nov 24"]
SESSION_TITLE = {
    "Nov 19": "Nov 19 · full speed, flat floor", "Nov 23": "Nov 23 · full speed, flat floor",
    "Nov 24": "Nov 24 · full speed, flat floor", "Dec 6": "Dec 6 · full speed, flat floor",
    "Dec 7": "Dec 7 · full speed, flat floor", "Dec 8 nominal": "Dec 8 · full speed, flat floor",
    "Dec 8 slow": "Dec 8 · slow paths, flat floor", "Dec 9 flat": "Dec 9 · slow paths, flat floor",
    "Dec 9 uneven": "Dec 9 · slow paths, uneven floor", "Gazebo Nov 24": "Gazebo simulation · Nov 24",
}
# What was driven and why (facts from the run logs and the git history).
SESSION_NOTES = {
    "Nov 19": "The first session on the robot, logged under the old path names figure8_004 and random_004. "
              "No replays: the live-plot tool that drew them was written on Nov 23.",
    "Nov 23": "Pure RL, the policy whose network outputs the speed and turn rate directly. One replay: its GIF "
              "file is named eight_lab8, but it shows the 17:29 pure-RL run.",
    "Nov 24": "The first residual RL policies (v1) next to their base controllers.",
    "Dec 6": "Both full-size star runs missed the goal: the star did not fit the lab floor and was halved "
             "that evening.",
    "Dec 7": "The half-size star and the rounded star at full speed, plus the sine; all seven misses were runs of "
             "pure pursuit or RL + pure pursuit on the two stars.",
    "Dec 8 nominal": "Four figure-eight runs at full speed before the switch to the slow paths.",
    "Dec 8 slow": "The slow paths, re-timed so that no wheel needs more than 0.17 m/s. Most of the results "
                  "table comes from this session.",
    "Dec 9 flat": "The Dec 9 retrained residual policies, and one Lab 8 run, on the slow paths.",
    "Dec 9 uneven": "The same slow paths on an uneven floor, with the flat-floor controllers unchanged and the "
                    "IMU logged. What the floor was is not documented. One Lab 8 run was filed with the "
                    "full-speed logs; its IMU record shows it was on this floor.",
    "Gazebo Nov 24": "The team's ROS 2 node in Gazebo Classic 11: five controllers on four paths, one run each "
                     "(the star is the full-size one). Gazebo logs two rows per 0.1 s of simulated time, so the "
                     "jitter column here is per 0.1 s.",
}
PATH = {"eight": "figure-eight", "sine": "sine", "spiral": "spiral", "star": "half-size star",
        "star_full": "full-size star", "star_round": "rounded star"}
LONG = {"lab8": "Lab 8 (point-offset controller, gains k = 1)", "lab8_tuned": "Lab 8 · Optuna-tuned gains",
        "pp": "Pure pursuit", "pp_tuned": "Pure pursuit · Optuna-tuned gains", "rl_pure": "Pure RL",
        "rl_lab8_v1": "RL + Lab 8 v1 (Nov 24)", "rl_lab8_dec9": "RL + Lab 8 · Dec 9 retrain",
        "rl_lab8_v2": "RL + Lab 8 v2", "rl_lab8_op": "RL + Lab 8 v3 · Optuna settings",
        "rl_lab8_smo": "RL + Lab 8 v4 · late-pose data", "rl_pp_v1": "RL + pure pursuit v1 (Nov 24)",
        "rl_pp_dec9": "RL + pure pursuit · Dec 9 retrain", "rl_pp_op": "RL + pure pursuit v3 · Optuna settings",
        "rl_pp_smo": "RL + pure pursuit v4 · late-pose data"}   # = website/analysis/common.py LONG


MONTH = {"11": "Nov", "12": "Dec"}


def esc(s):
    return html.escape(str(s), quote=True)


def cm(x):
    """website number style: 2 decimals, 1 decimal at >= 10 cm"""
    return f"{x:.1f}" if abs(x) >= 9.995 else f"{x:.2f}"


def sentence(s):
    return s[:1].upper() + s[1:]


def hhmm(t):
    return t[11:16]


def slug(s):
    return "session-" + s.lower().replace(" ", "-")


def load():
    with open(RUNS_CSV, newline="") as f:
        runs = list(csv.DictReader(f))
    for r in runs:
        r["rms"] = float(r["rms_cm"])
        r["goal"] = r["reached_goal"] == "True"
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
        day = "" if other["date"][:10] == r["start_time"][:10] else f"{MONTH[other['date'][5:7]]} {int(other['date'][8:10])}, "
        if other.get("flag") == "mislabeled_gif":
            notes.append(f"no replay: the only GIF of these runs (file named eight_lab8) shows the run of "
                         f"{day}{hhmm(other['date'])}")
        else:
            notes.append(f"no replay: the GIF of the same name shows the run of {day}{hhmm(other['date'])}")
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
    title = (f"{vid['label']} · {path} · {r['floor']} floor · {r['start_time'][:16]} · logged RMS "
             f"{cm(r['rms'])} cm · {'reached the goal' if r['goal'] else 'missed the goal'}")
    aria = f"Replay (odometry animation): {r['label']}, {path}, {hhmm(r['start_time'])}"
    return (f'<td class="runs-rp"><a class="runs-replay" href="{{{{root}}}}{esc(vid["video"])}" '
            f'data-poster="{{{{root}}}}{esc(vid["poster"])}" data-title="{esc(title)}" aria-label="{esc(aria)}">'
            f'<img src="{{{{root}}}}{esc(thumb(vid))}" width="36" height="42" alt="" loading="lazy" '
            f'decoding="async"><span>Replay</span></a></td>')


def row(r, vid, shown_by, gazebo, best_id):
    notes = notes_for(r, vid, shown_by)
    if r["run_id"] == best_id:
        notes.insert(0, "lowest error of any real run")
    floor = {"flat": "flat", "uneven": "uneven", "flat-uncertain": "flat?", "sim": "simulated"}[r["floor"]]
    jit = r["jitter_per_0p1s_rad_s"] if gazebo else r["jitter_rad_s_per_step"]
    cells = [
        f'<td class="l">{esc(r["start_time"][11:]) if r["start_time"] else DASH}</td>',
        f'<td class="l">{esc(PATH[r["path"].replace("_slow", "")])}</td>',
        f'<td class="l">{"slow" if r["speed"] == "slow" else "full"}</td>',
        f'<td class="l">{floor}</td>',
        f'<td class="l"><span title="{esc(LONG[r["controller_key"]])}">{esc(r["label"])}</span></td>',
        f"<td>{cm(r['rms'])}</td>",
        f'<td class="l">{"reached" if r["goal"] else "<b>missed</b>"}</td>',
        f"<td>{float(jit):.3f}</td>",
        replay_cell(r, vid),
        f'<td class="l wrap-cell runs-note">{esc(sentence("; ".join(notes)))}</td>',
    ]
    return f'<tr id="run-{esc(r["run_id"])}">' + "".join(cells) + "</tr>"


def session_block(name, rs, vids, shown_by, best_id):
    gazebo = name.startswith("Gazebo")
    rs = sorted(rs, key=lambda r: (r["start_time"], r["path"], r["controller_key"]))
    n, goals = len(rs), sum(r["goal"] for r in rs)
    med = statistics.median(r["rms"] for r in rs)
    nrep = sum(r["run_id"] in vids for r in rs)
    when = f"{hhmm(rs[0]['start_time'])}{DASH}{hhmm(rs[-1]['start_time'])} · " if not gazebo else ""
    paths = sorted({PATH[r["path"].replace("_slow", "")] for r in rs})
    ctrls = []
    for r in rs:
        if r["label"] not in ctrls:
            ctrls.append(r["label"])
    meta = (f"{n} runs · {when}{goals} reached the goal · median {cm(med)} cm"
            + (f" · {nrep} {'replay' if nrep == 1 else 'replays'}" if nrep else ""))
    jhead = "Turn jitter per 0.1 s (rad/s)" if gazebo else "Turn jitter (rad/s per step)"
    head = ["Time", "Path", "Speed", "Floor", "Controller", "RMS error (cm)", "Goal", jhead, "Replay", "Note"]
    ths = "".join(f'<th scope="col"{" class=l" if h not in ("RMS error (cm)", jhead) else ""}>{h}</th>'
                  for h in head)
    body = "\n".join(row(r, vids.get(r["run_id"]), shown_by, gazebo, best_id) for r in rs)
    cap = (f"<b>{esc(SESSION_TITLE[name])}.</b> Paths: {esc(', '.join(paths))}. "
           f"Controllers: {esc(', '.join(ctrls))}. {esc(SESSION_NOTES[name])}")
    return f"""<details class="more runs-session" id="{slug(name)}">
<summary><span class="runs-s-title">{esc(SESSION_TITLE[name])}</span> <span class="runs-s-meta">{meta}</span></summary>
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
        by[r["session"]].append(r)
    assert set(by) == set(SESSIONS), set(by) ^ set(SESSIONS)
    assert all(v["run_id"] in {r["run_id"] for r in runs} for v in vids.values())
    n_flat = sum(r["floor"] in ("flat", "flat-uncertain") for r in real)
    n_unc = sum(r["floor"] == "flat-uncertain" for r in real)
    n_uneven = sum(r["floor"] == "uneven" for r in real)
    goals = sum(r["goal"] for r in real)
    days = len({r["start_time"][:10] for r in real})
    minutes = sum(float(r["duration_s"]) for r in real) / 60
    n_rep = sum(r["run_id"] in vids for r in real)
    stats = [(f"{len(real)}", f"real-robot runs on {days} days, {minutes:.0f} min of driving"),
             (f"{goals} of {len(real)}", "reached the goal"),
             (f"{len(gz)}", "Gazebo runs, all reached the goal" if all(r["goal"] for r in gz) else "Gazebo runs"),
             (f"{n_rep}", "runs with a replay")]
    stats_html = "".join(f'<div class="stat"><b>{a}</b><span>{esc(b)}</span></div>' for a, b in stats)
    sessions_html = "\n".join(session_block(s, by[s], vids, shown_by, best["run_id"]) for s in SESSIONS)

    page = f"""<!-- title: Every run -->
<!-- description: Every logged run of the TurtleBot3 tracking project: all {len(real)} real-robot runs and the {len(gz)} Gazebo runs, session by session, with the replay (an animation of the logged odometry, not camera video) of each run that has one. -->
<!-- generated by website/runs_page.py from docs/data/runs.csv and website/data/run_videos.json; edit the script, not this file -->
<section class="band runs-page" aria-labelledby="runs-h"><div class="wrap">
<p class="kicker"><a href="{{{{root}}}}index.html#results">Results</a> · every run</p>
<h1 id="runs-h">Every logged run</h1>
<p class="lede">All {len(real)} runs on the real robot and the {len(gz)} Gazebo runs, session by session, with
the replay of each run that has one. The results tables on the main page are built from these runs.</p>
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
less (see <a href="{{{{root}}}}index.html#jitter">why it jittered</a>).</li>
<li><b>Floor</b>: flat (lab floor), uneven (Dec 9 evening), or “flat?” for {n_unc} Lab 8 runs whose floor is
uncertain ({n_flat} runs are filed as flat, {n_uneven} as uneven). Times are the lab PC's local time.</li>
<li><b>Controller names</b>: v1 = the first residual policies (Nov 24), v2 = a smaller correction band with a smoothness term,
v3 = settings found by Optuna, v4 = trained on late poses, Dec 9 = v1's hand-set settings retrained on Dec 9 (it
replaced v1 under the same file names); “tuned” = gains tuned by Optuna in simulation. Hover a name for its full form.</li>
</ul>
</div>
<div class="prose">
<h2 class="sub" id="replays">What the replays are</h2>
<ul>
<li>Each replay is the team's live-plot GIF of the run, converted to MP4: an <b>animated plot of the robot's
logged wheel odometry</b> over the reference, drawn while the robot drove. It is not camera video. Grey
dashed: reference; red: tracked point; faint blue: robot centre; blue disc: the robot; black ring: where the
point should be at that moment. The strip above the plot gives the logged RMS error.</li>
<li>The GIF file names carry no time, so a repeat overwrote the earlier GIF: each GIF shows the
<b>last run of its name</b>, with one exception (the first of two RL+Lab 8 v4 runs on the slow spiral,
Dec 8). {n_rep} of the {len(real)} real runs have a replay; the Nov 19 runs (before the tool existed) and
the Gazebo runs have none.</li>
<li>One GIF is misnamed: <code>runs/real/eight_lab8.gif</code> shows a pure-RL run (Nov 23, 17:29) and is
listed under that run.</li>
<li>The box inside the plot also counts the settling time after the path ends, so its RMS can differ from
the logged one, most for runs that missed the goal.</li>
</ul>
</div>
</div>

<p class="runs-data">Every column of these tables, and more per run (maximum and final error, distance,
time at the speed limit, odometry stalls, the policy file), is in <a href="{{{{root}}}}data/runs.csv">data/runs.csv</a>;
the columns are defined on the <a href="{{{{root}}}}data/index.html#csv-runs">data page</a>. Not listed here:
20 Lab 8 runs on an uneven floor on Dec 8 (15:40{DASH}16:33), which were committed and then deleted from the
repository on Dec 9 with no reason recorded, and any run deleted before it was committed (the lab guide
allowed deleting bad runs).</p>

<h2 class="sub" id="sessions">Sessions</h2>
<p class="runs-tools" hidden><button type="button" data-runs="open">Open all sessions</button>
<button type="button" data-runs="close">Close all</button></p>
{sessions_html}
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
    print(f"{OUT.relative_to(ROOT)}: {len(runs)} runs in {len(SESSIONS)} sessions, {len(vids)} replays, "
          f"{len(page) // 1024} KB")


if __name__ == "__main__":
    main()
