"""Project history, scope and rigor (domain prefix: history).

    python3 presentation/figures/fig_history.py              # all figures + derived tables
    python3 presentation/figures/fig_history.py --run-tests  # also re-run the 4 repo test scripts first

Sources (nothing is typed in by hand except the milestone wording, each tied to a commit):
  * git history of origin/terrain at its showcase head 346746b (all 31 project commits; the later
    presentation commit is excluded), read with `git log` / `git show` / `git ls-tree`;
  * runs/*/*.json + .csv (161 real-robot runs, 20 Gazebo runs), the 20 real-robot runs that were
    logged in commit cea76c5 and deleted again in 8e3f3eb (read back from git), rosbag metadata;
  * policies/*.npz metadata, results/*.md|json|csv;
  * the repo's own test scripts sim/test_*.py, run here on CPU (--run-tests); their printed
    results are kept in presentation/data/history_tests_raw.txt and parsed into history_tests.csv.

Writes presentation/data/history_*.csv and presentation/out/history_*.png.
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, "/home/user/tb3_project_fork/presentation/figures")
import style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = S.ROOT
GIT_HEAD = "346746b"          # origin/terrain head when the showcase figures were made
REMOVED_ADD, REMOVED_DEL = "cea76c5", "8e3f3eb"   # Dec 8 uneven runs: logged, then deleted
PREFIX = "history"


# ====================================================================== helpers
def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                          check=True).stdout


def git_blob(rev_path: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), "show", rev_path], capture_output=True,
                          check=True).stdout


def px(v):
    return S.pt(v)


def fs(kind="tick"):
    return S.pt(S.FS[kind])


# ====================================================================== git history
PERSON = {"Xueheng Zhou": "Xueheng Zhou", "Dylan Zu": "Dylan Zu",
          "dz3849": "Dylan Zu"}   # dz3849 -> Dylan Zu is inferred (see notes), not verified


def commit_table() -> pd.DataFrame:
    """Every project commit reachable from GIT_HEAD, oldest first (emails are not kept)."""
    fmt = "%h%x1f%H%x1f%an%x1f%ad%x1f%s%x1f%P%x1f%B%x1e"
    raw = git("log", GIT_HEAD, f"--format={fmt}", "--date=iso-strict", "--reverse")
    rows = []
    for rec in raw.split("\x1e"):
        rec = rec.strip("\n")
        if not rec:
            continue
        h, H, an, ad, subj, parents, body = rec.split("\x1f")
        num = git("show", "--numstat", "--format=", "-m", "--first-parent", h)
        ins = dele = files = ins_data = 0
        for line in num.splitlines():
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            a, d, path = parts
            files += 1
            if a == "-":           # binary
                continue
            if path.startswith("runs/"):
                ins_data += int(a)
            else:
                ins += int(a)
                dele += int(d)
        branches = [b.strip().replace("origin/", "") for b in
                    git("branch", "-r", "--contains", h).splitlines() if "claude/" not in b]
        rows.append(dict(
            hash=h, datetime=ad[:16].replace("T", " "), tz=ad[-6:], author=an, person=PERSON.get(an, an),
            subject=subj, merge=len(parents.split()) > 1, files=files,
            lines_added_excl_runs=ins, lines_deleted_excl_runs=dele, lines_added_runs=ins_data,
            ai_coauthor_trailer=bool(re.search(r"co-authored-by:\s*claude", body, re.I)),
            branches=" ".join(sorted(branches))))
    return pd.DataFrame(rows)


# ====================================================================== runs
def classify_condition(folder: str, run: str, traj: str) -> str:
    # star_slow_lab8_20261209-202305 sits in runs/real but was driven on the uneven course:
    # committed together with runs/slow_uneven/star_lab8.gif (346746b), IMU max pitch 7.9 deg
    # (uneven runs 6.0-8.7 deg, flat runs that logged the IMU <= 4.8 deg).
    if folder in ("slow_uneven", "slower_real_uneven") or run == "star_slow_lab8_20261209-202305":
        return "uneven"
    return "slow" if traj.endswith("_slow") else "nominal"


def run_table() -> pd.DataFrame:
    rows = []
    for folder in ["ros", "real", "slower_real", "slow_uneven", "gazebo"]:
        for jf in sorted((S.RUNS / folder).glob("*.json")):
            d = json.loads(jf.read_text())
            name = jf.stem
            when = S.parse_run_time(name)
            if folder == "gazebo":
                when = None
            meta = S.controller_meta(d["controller"], when)
            df = S.load_run(jf.with_suffix(".csv"))
            rms = S.rms(df.err_cm[df.t <= d["ref_duration_s"] + 1e-9])
            assert abs(rms - d["offset_point_rms_err_cm"]) < 1e-3, (jf, rms)
            rows.append(dict(
                env="gazebo" if folder == "gazebo" else "real", folder=folder, run=name,
                datetime=when, date=(when.date() if when else pd.NaT), trajectory=d["trajectory"],
                controller=d["controller"], family=meta["family"], variant=meta["variant"],
                condition=classify_condition(folder, name, d["trajectory"]), rms_cm=rms,
                end_reason=d["end_reason"], run_s=d["run_duration_s"], ref_s=d["ref_duration_s"],
                in_repo=True, imu_msgs=d.get("imu_msgs"), pose_source=d.get("pose_source", "odom (not logged)")))
    # the Dec 8 uneven-ground runs that were logged (cea76c5) and later deleted (8e3f3eb)
    names = git("ls-tree", "--name-only", REMOVED_ADD, "runs/slower_real_uneven/").split()
    for p in sorted(n for n in names if n.endswith(".json")):
        d = json.loads(git_blob(f"{REMOVED_ADD}:{p}"))
        name = Path(p).stem
        when = S.parse_run_time(name)
        meta = S.controller_meta(d["controller"], when)
        df = S.load_run(io.BytesIO(git_blob(f"{REMOVED_ADD}:{p[:-5]}.csv")))   # read_csv takes a buffer
        rms = S.rms(df.err_cm[df.t <= d["ref_duration_s"] + 1e-9])
        assert abs(rms - d["offset_point_rms_err_cm"]) < 1e-3
        rows.append(dict(
            env="real", folder="slower_real_uneven (deleted)", run=name, datetime=when, date=when.date(),
            trajectory=d["trajectory"], controller=d["controller"], family=meta["family"],
            variant=meta["variant"], condition="uneven", rms_cm=rms, end_reason=d["end_reason"],
            run_s=d["run_duration_s"], ref_s=d["ref_duration_s"], in_repo=False, imu_msgs=None,
            pose_source="odom (not logged)"))
    return pd.DataFrame(rows)


def session_key(r) -> str:
    """Session = calendar day + what was driven (matches the real-robot figures' grouping)."""
    d = r.datetime
    tag = {"nominal": "nominal", "slow": "slow", "uneven": "uneven"}[r.condition]
    if not r.in_repo:
        tag = "uneven_removed"
    return f"{d:%m-%d}_{tag}"


def rosbag_table() -> pd.DataFrame:
    import yaml
    rows = []
    for meta in sorted(S.RUNS.glob("real_*/metadata.yaml")):
        m = yaml.safe_load(meta.read_text())["rosbag2_bagfile_information"]
        t0 = m["starting_time"]["nanoseconds_since_epoch"] / 1e9
        local = datetime.fromtimestamp(t0, timezone(timedelta(hours=-8)))   # PST (UTC-8)
        rows.append(dict(bag=meta.parent.name, start_pst=f"{local:%Y-%m-%d %H:%M:%S}",
                         duration_s=m["duration"]["nanoseconds"] / 1e9, messages=m["message_count"],
                         topics=" ".join(f"{t['topic_metadata']['name']}:{t['message_count']}"
                                         for t in m["topics_with_message_count"])))
    return pd.DataFrame(rows)


# ====================================================================== code size
# every tracked code file at GIT_HEAD -> subsystem (an unknown file raises, so the map stays complete)
SUBSYS_ORDER = ["Simulator & paths", "RL & training", "Tuning (Optuna)", "Benchmarks & analysis",
                "ROS 2 node & tools", "Terrain, IMU & AR tags", "Tests"]
CODE_MAP = {
    "sim/tb3sim/sim.py": 0, "sim/tb3sim/burger.xml": 0, "sim/tb3sim/trajectories.py": 0,
    "sim/tb3sim/controllers.py": 0, "sim/tb3sim/runners.py": 0, "sim/sanity_check.py": 0,
    "sim/tb3sim/__init__.py": 0,
    "sim/tb3sim/rl.py": 1, "sim/train_rl.py": 1, "sim/tb3sim/dataset.py": 1,
    "ros2_ws/src/tb3_tracking/tb3_tracking/rl_policy.py": 1,
    "sim/tune_classical.py": 2, "sim/tune_rl.py": 2, "sim/tune_gains.py": 2,
    "sim/benchmark_lab8.py": 3, "sim/benchmark_controllers.py": 3, "sim/benchmark_terrain.py": 3,
    "sim/compare_ros_runs.py": 3, "sim/analyze_difficulty.py": 3, "sim/check_residual.py": 3,
    "sim/make_gifs.py": 3,
    "ros2_ws/src/tb3_tracking/tb3_tracking/track.py": 4,
    "ros2_ws/src/tb3_tracking/tb3_tracking/controllers.py": 4,
    "ros2_ws/src/tb3_tracking/tb3_tracking/reference.py": 4,
    "ros2_ws/src/tb3_tracking/tb3_tracking/pure_pursuit.py": 4,
    "ros2_ws/src/tb3_tracking/tb3_tracking/live_plot.py": 4,
    "ros2_ws/src/tb3_tracking/tb3_tracking/plot_run.py": 4,
    "ros2_ws/src/tb3_tracking/tb3_tracking/__init__.py": 4,
    "ros2_ws/src/tb3_tracking/launch/sim_world.launch.py": 4,
    "ros2_ws/src/tb3_tracking/setup.py": 4, "ros2_ws/src/tb3_tracking/setup.cfg": 4,
    "ros2_ws/src/tb3_tracking/package.xml": 4,
    "sim/tb3sim/terrain.py": 5,
    "ros2_ws/src/tb3_tracking/tb3_tracking/lab8_imu.py": 5,
    "ros2_ws/src/tb3_tracking/tb3_tracking/tip_guard.py": 5,
    "ros2_ws/src/tb3_tracking/tb3_tracking/artag.py": 5,
    "ros2_ws/src/tb3_tracking/tb3_tracking/pose_fusion.py": 5,
    "ros2_ws/src/tb3_tracking/tb3_tracking/tag_tools.py": 5,
    "ros2_ws/src/tb3_tracking/config/arena_tags.yaml": 5,
    "sim/test_controller_parity.py": 6, "sim/test_rl_parity.py": 6, "sim/test_node_offline.py": 6,
    "sim/test_artag.py": 6,
}
DOCS = ["README.md", "LAB_GUIDE.md", "SYSTEM_SUMMARY.md"]
CLASS_CODE = ["sim/tb3sim/lab8_ref/__init__.py", "sim/tb3sim/lab8_ref/trajectory.py"]   # copied unchanged
IGNORED = [".gitignore", "requirements-sim.txt", "requirements-train.txt",
           "ros2_ws/src/tb3_tracking/resource/tb3_tracking"]
DATA_PREFIXES = ("runs/", "results/", "policies/", "trajectories/", "courses/", "presentation/",
                 "sim/tb3sim/assets/")


def loc_table(rev=GIT_HEAD) -> pd.DataFrame:
    rows = []
    for path in git("ls-tree", "-r", "--name-only", rev).split("\n"):
        if not path or path.startswith(DATA_PREFIXES) or path in IGNORED:
            continue
        text = git_blob(f"{rev}:{path}").decode("utf-8", "replace")
        lines = text.splitlines()
        nonblank = sum(1 for ln in lines if ln.strip())
        if path in DOCS:
            kind, sub = "docs", "Docs (Markdown)"
        elif path in CLASS_CODE:
            kind, sub = "class code (copied, not counted)", "Class Lab 8 planner (copied)"
        elif path in CODE_MAP:
            kind, sub = "code", SUBSYS_ORDER[CODE_MAP[path]]
        else:
            raise KeyError(f"unclassified file {path}: add it to CODE_MAP")
        rows.append(dict(path=path, kind=kind, subsystem=sub, lines=len(lines), nonblank=nonblank))
    return pd.DataFrame(rows)


def blame_by_person(loc: pd.DataFrame) -> pd.DataFrame:
    """Surviving non-blank lines at GIT_HEAD by commit author (git blame): a rough proxy only."""
    cnt = Counter()
    for path in loc[loc.kind.isin(["code", "docs"])].path:
        out = git("blame", "--line-porcelain", GIT_HEAD, "--", path)
        author = None
        for line in out.splitlines():
            if line.startswith("author "):
                author = line[7:]
            elif line.startswith("\t"):
                if line[1:].strip():
                    kind = "docs" if path in DOCS else "code"
                    cnt[(PERSON.get(author, author), kind)] += 1
    return pd.DataFrame([dict(person=p, kind=k, nonblank_lines=n) for (p, k), n in sorted(cnt.items())])


# ====================================================================== policies
def policy_history() -> pd.DataFrame:
    """Every distinct policy file ever committed (by blob), with its training metadata."""
    seen = {}
    log = git("log", GIT_HEAD, "--format=%h %ad", "--date=format:%Y-%m-%d %H:%M", "--reverse",
              "--raw", "--no-abbrev", "-m", "--first-parent", "--", "policies/")
    cur = None
    for line in log.splitlines():
        if line and not line.startswith(":"):
            cur = line.split(" ", 1)
            continue
        if line.startswith(":"):
            meta, path = line.split("\t", 1)
            path = path.split("\t")[-1]
            blob = meta.split()[3]
            if set(blob) == {"0"} or blob in seen:
                continue
            seen[blob] = dict(first_commit=cur[0][:7], first_date=cur[1], file=path.split("/")[-1], blob=blob[:10])
    rows = []
    for blob, r in seen.items():
        z = np.load(io.BytesIO(git_blob(blob)), allow_pickle=True)
        get = lambda k: (z[k].item() if k in z and z[k].size == 1 else None)   # noqa: E731
        nparam = int(sum(z[k].size for k in z.files if k[0] in "Wb" and k[1:].isdigit()))
        rows.append(dict(**r, base=get("base") or "none (pure RL)", dv=get("dv"), dw=get("dw"),
                         steps_best=get("steps"), val_rms_cm=get("val_rms_cm"), late=get("late"),
                         terrain=get("terrain"), dr=get("dr"), obs_version=get("obs_version"), params=nparam))
    df = pd.DataFrame(rows).sort_values(["first_date", "file"]).reset_index(drop=True)
    # still in policies/ at GIT_HEAD?
    now = {ln.split()[2][:10]: ln.split("\t")[1].split("/")[-1]
           for ln in git("ls-tree", GIT_HEAD, "policies/").splitlines()}
    df["at_head_as"] = [now.get(b, "") for b in df.blob]
    return df


# ====================================================================== tests
TESTS = ["test_controller_parity.py", "test_rl_parity.py", "test_node_offline.py", "test_artag.py"]


def run_tests():
    """Run the repo's 4 test scripts (CPU, timeout 900 s each); keep their printed output.

    test_node_offline.py is run from an in-memory copy whose only change is the print format
    (6.3f -> .7f), so the node-vs-simulation differences can be read to 1e-7 cm; its logic,
    tolerance (0.01 cm) and PASS/FAIL line are untouched. OpenCV (needed by test_artag.py) is
    taken from $HISTORY_CV2_PATH if set (it is not part of this machine's Python)."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", JAX_PLATFORMS="cpu")
    if os.environ.get("HISTORY_CV2_PATH"):
        env["PYTHONPATH"] = os.environ["HISTORY_CV2_PATH"]
    out = []
    for t in TESTS:
        f = ROOT / "sim" / t
        if t == "test_node_offline.py":
            code = ("import sys;f=%r;src=open(f).read();assert src.count('6.3f')==4;"
                    "src=src.replace('6.3f','.7f');sys.path.insert(0,%r);"
                    "exec(compile(src,f,'exec'),{'__file__':f,'__name__':'__main__'})") % (str(f), str(f.parent))
            cmd = ["timeout", "900", sys.executable, "-c", code]
        else:
            cmd = ["timeout", "900", sys.executable, t]
        t0 = time.time()
        p = subprocess.run(cmd, cwd=ROOT / "sim", env=env, capture_output=True, text=True)
        dt = time.time() - t0
        text = "\n".join(ln for ln in (p.stdout + p.stderr).splitlines() if "warp" not in ln)
        out.append(f"### {t}  (exit code {p.returncode}, {dt:.1f} s wall, CPU)\n{text}\n")
        print(f"{t}: exit {p.returncode} in {dt:.0f} s")
    (S.DATA / f"{PREFIX}_tests_raw.txt").write_text(
        f"# Output of the repo's test scripts, run {datetime.now():%Y-%m-%d %H:%M} on CPU "
        f"(4 cores, no GPU) from sim/ at the working tree of {GIT_HEAD}+presentation.\n\n" + "\n".join(out))


def parse_tests() -> pd.DataFrame:
    raw = (S.DATA / f"{PREFIX}_tests_raw.txt").read_text()
    sec = {m.group(1): m.group(0) for m in re.finditer(r"### (\S+)  \(exit code.*?(?=\n### |\Z)", raw, re.S)}

    def num(pat, txt):
        m = re.search(pat, txt)
        assert m, pat
        return float(m.group(1))

    def exitcode(t):
        return int(re.search(r"exit code (-?\d+)", sec[t]).group(1))

    rows = []
    cp, rp, no, ar = (sec[t] for t in TESTS)
    E = r"([0-9.]+e[+-]\d+)"
    # ---- test_controller_parity.py (tolerance 1e-9 on (v, w) or on the gravity vector)
    for label, pat, n in [
            ("Lab 8 controller", r"max \|JAX - NumPy\| over 2000 random cases: " + E, 2000),
            ("Lab 8 + integral + IMU feed-forward", r"lab8_imu NumPy vs JAX: " + E, 300),
            ("its default gains = class Lab 8", r"lab8_imu\(defaults\) vs class Lab 8: " + E, 300),
            ("IMU gravity direction (node vs sim)", r"IMU gravity \(node vs simulator\): " + E, 300),
            ("Pure pursuit + IMU feed-forward", r"pp_imu NumPy vs JAX: " + E, 300),
            ("its default gains = pure pursuit", r"pp_imu\(defaults\) vs pure pursuit: " + E, 300),
            ("Tip guard (braking limiter)", r"tip guard NumPy vs JAX: " + E, 300)]:
        rows.append(dict(test="test_controller_parity.py", check=label, kind="parity",
                         value=num(pat, cp), tol=1e-9, cases=n,
                         unit="unit vector" if label.startswith("IMU gravity") else "m/s, rad/s",
                         exit_code=exitcode("test_controller_parity.py")))
    # ---- test_rl_parity.py
    for label, pat, n, tol in [
            ("RL policy: pure and residual", r"1\. policy NumPy vs JAX.*?max difference " + E, 4000, 1e-9),
            ("RL policy, terrain obs. (IMU, odom)", r"1b\. .*?max action difference " + E, 500, 1e-9),
            ("Residual on pure pursuit, node class", r"1c\. .*?max difference " + E, 300, 1e-9),
            ("Pure pursuit", r"3a\. .*?max difference " + E, 2000, 1e-9),
            ("Reference look-ahead (4 paths)", r"2\. lookahead .*?max difference " + E, 4, 1e-4),
            ("Centre path for pure pursuit (4 paths)", r"3b\. .*?max difference " + E, 4, 1e-4)]:
        rows.append(dict(test="test_rl_parity.py", check=label, kind="parity", value=num(pat, rp), tol=tol,
                         unit="m/s, rad/s" if tol == 1e-9 else "m, m/s, rad", cases=n,
                         exit_code=exitcode("test_rl_parity.py")))
    # ---- test_node_offline.py: per controller x path, |node RMS - sim RMS| (cm), tolerance 0.01 cm
    diffs = {}
    for line in no.splitlines():
        m = re.match(r"(\w+)\s+((?:[0-9.]+ / [0-9.]+\s*){4})$", line.strip())
        if m:
            pairs = re.findall(r"([0-9.]+) / ([0-9.]+)", m.group(2))
            diffs[m.group(1)] = [abs(float(a) - float(b)) for a, b in pairs]
    terrain = [c for c in diffs if c.endswith("_terrain")]
    flat = [c for c in diffs if c not in terrain]
    assert len(flat) == 13 and len(terrain) == 4, diffs.keys()
    for label, names in [(f"Whole node vs sim: {len(flat)} flat controllers", flat),
                         (f"Whole node vs sim: {len(terrain)} terrain controllers", terrain)]:
        v = max(max(diffs[c]) for c in names)
        worst = max(names, key=lambda c: max(diffs[c]))
        rows.append(dict(test="test_node_offline.py", check=label, kind="parity", value=v, tol=0.01,
                         unit="cm (RMS error)", cases=4 * len(names), worst=worst,
                         exit_code=exitcode("test_node_offline.py")))
    # ---- test_artag.py: accuracy on synthetic camera images (cm), pass limits from the script
    cams = re.findall(r"1\. localizer, ([^:]+): tags in view in (\d+)/60 random poses; position error median "
                      r"([0-9.]+) cm, 95 % ([0-9.]+) cm, max ([0-9.]+) cm; yaw median ([0-9.]+) deg, 95 % ([0-9.]+) deg", ar)
    assert len(cams) == 2
    limit_median = {"lab camera": 3.0, "1280x720": 1.5}
    for name, seen, med, p95, mx, ymed, y95 in cams:
        short = "Lab camera 640x480" if name.startswith("lab camera") else "Top camera 1280x720"
        lim = 3.0 if name.startswith("lab camera") else 1.5
        rows += [dict(test="test_artag.py", check=f"{short}: median", kind="accuracy", value=float(med),
                      tol=lim, unit="cm", cases=int(seen), exit_code=exitcode("test_artag.py")),
                 dict(test="test_artag.py", check=f"{short}: 95th percentile", kind="accuracy",
                      value=float(p95), tol=10.0, unit="cm", cases=int(seen), exit_code=exitcode("test_artag.py")),
                 dict(test="test_artag.py", check=f"{short}: yaw 95th percentile", kind="accuracy_deg",
                      value=float(y95), tol=4.0, unit="deg", cases=int(seen), exit_code=exitcode("test_artag.py"))]
    m = re.search(r"2\. fusion: odometry alone ends ([0-9.]+) cm off.*?fused RMS ([0-9.]+) cm, max ([0-9.]+) cm; "
                  r"(\d+) fixes used, (\d+) rejected \((\d+) outliers injected\)", ar)
    rows += [dict(test="test_artag.py", check="Fused with odometry: RMS", kind="accuracy", value=float(m.group(2)),
                  tol=2.0, unit="cm", cases=int(m.group(4)), exit_code=exitcode("test_artag.py")),
             dict(test="test_artag.py", check="Fused with odometry: max", kind="accuracy", value=float(m.group(3)),
                  tol=5.0, unit="cm", cases=int(m.group(4)), exit_code=exitcode("test_artag.py")),
             dict(test="test_artag.py", check="Odometry alone after 60 s (context)", kind="context",
                  value=float(m.group(1)), tol=np.nan, unit="cm", cases=1, exit_code=exitcode("test_artag.py")),
             dict(test="test_artag.py", check="Outliers rejected / injected", kind="context",
                  value=float(m.group(5)), tol=float(m.group(6)), unit="count", cases=int(m.group(6)),
                  exit_code=exitcode("test_artag.py"))]
    df = pd.DataFrame(rows)
    df["passes"] = [(r.value <= r.tol) if r.kind in ("parity", "accuracy", "accuracy_deg") else np.nan
                    for r in df.itertuples()]
    df["pass_line"] = [("PASS" in sec[r.test].split("\n", 1)[1]) and ("FAIL" not in sec[r.test])
                       for r in df.itertuples()]
    return df


# ====================================================================== figure: timeline
TL_START = datetime(2026, 11, 19)
TL_END = datetime(2026, 12, 10)                    # end of Dec 9
GAP = (datetime(2026, 11, 25), datetime(2026, 12, 5))   # no commits, no runs
ACTIVE_W = {datetime(2026, 11, 19): 1.0, datetime(2026, 11, 22): 0.9, datetime(2026, 11, 23): 1.05,
            datetime(2026, 11, 24): 1.05, datetime(2026, 12, 5): 0.9, datetime(2026, 12, 6): 1.3,
            datetime(2026, 12, 7): 1.0, datetime(2026, 12, 8): 1.2, datetime(2026, 12, 9): 1.8}
IDLE_W, GAP_W = 0.3, 1.2


def day_segments():
    """[(day_start, x0, width)] with the Nov 25 - Dec 4 stretch folded into one segment."""
    segs, x, d = [], 0.0, TL_START
    while d < TL_END:
        if d == GAP[0]:
            segs.append((d, x, GAP_W, (GAP[1] - GAP[0]).days))
            x += GAP_W
            d = GAP[1]
            continue
        w = ACTIVE_W.get(d, IDLE_W)
        segs.append((d, x, w, 1))
        x += w
        d += timedelta(days=1)
    return segs


SEGS = day_segments()
X_END = SEGS[-1][1] + SEGS[-1][2]


def tx(t: datetime) -> float:
    for d, x0, w, ndays in SEGS:
        end = d + timedelta(days=ndays)
        if d <= t < end:
            return x0 + w * (t - d).total_seconds() / (end - d).total_seconds()
    raise ValueError(t)


def T(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M")


# (lane, time, label, commit) -- wording is mine; every event is a commit in the history, placed at
# the commit time, except the two uneven-run batches, placed at their first run's log time (the runs
# were committed later: cea76c5 Dec 9 18:47, 8e3f3eb 19:53, 346746b 20:27)
RUN_TIME_EVENTS = {"First uneven runs", "Uneven runs + IMU"}
LANES = ["Simulation & RL", "ROS 2 & Gazebo", "Real-robot runs", "Terrain & safety", "Tuning & analysis"]
EVENTS = [
    (0, "2026-11-19 14:59", "MJX Burger + Lab 8", "5f43630"),
    (0, "2026-11-22 14:10", "4 test paths", "1f13831 3cbfc29"),
    (0, "2026-11-23 10:33", "Pure RL (PPO)", "3f2d25d"),
    (0, "2026-11-24 12:52", "Pure pursuit + residual RL", "6c32ea0"),
    (0, "2026-12-06 13:59", "Late-pose RL", "55e8085"),
    (0, "2026-12-06 13:59", "2000-path dataset", "55e8085"),
    (0, "2026-12-06 17:31", "Half-size star", "bdfc633 00d5928"),
    (0, "2026-12-08 10:20", "Slow paths", "1511975"),
    (0, "2026-12-09 12:34", "RL retrained", "338e6a2"),
    (1, "2026-11-19 15:52", "ROS 2 node", "2c2af7f"),
    (1, "2026-11-23 16:51", "Live view, GIFs", "2030342"),
    (1, "2026-11-24 13:32", "Gazebo: 20 runs", "9198585"),
    (1, "2026-12-06 14:47", "Policies by name", "4040928"),
    (1, "2026-12-08 10:20", "Tuned gains in node", "1511975"),
    (1, "2026-12-09 12:34", "Branches merged", "338e6a2"),
    # the node subscribed to /imu since the terrain branch (ab62965); 3b2fd8e switched it to
    # sensor-data QoS so the IMU arrives either way, and logged imu_msgs
    (1, "2026-12-09 16:09", "IMU QoS fix", "3b2fd8e"),
    (3, "2026-12-05 03:16", "Terrain sim, tip guard, AR tags", "ab62965"),
    (3, "2026-12-08 15:40", "First uneven runs", "cea76c5"),
    (3, "2026-12-09 14:45", "Terrain-trained RL", "6883d7d 3a6df86"),
    (3, "2026-12-09 17:23", "Uneven runs + IMU", "8e3f3eb 346746b"),
    (4, "2026-11-19 14:59", "Lab 8 benchmark", "5f43630"),
    (4, "2026-11-24 12:52", "Delay benchmark", "6c32ea0"),
    (4, "2026-12-06 13:59", "Optuna: RL settings", "55e8085"),
    (4, "2026-12-06 13:59", "Path difficulty", "55e8085"),
    (4, "2026-12-08 10:20", "Optuna: classical gains", "1511975"),
    # results/classical_vs_rl.md was first written in 1511975 (Dec 8); 47dc762 rebuilt it
    (4, "2026-12-09 13:52", "Classical vs RL rebuilt", "47dc762"),
]


def fig_timeline(runs: pd.DataFrame):
    W, H = 1664, 720
    fig = plt.figure(figsize=(W / 100, H / 100))
    left, right, bottom, top = 262, 14, 76, 8
    ax = fig.add_axes([left / W, bottom / H, (W - left - right) / W, (H - top - bottom) / H])
    nl = len(LANES)
    ax.set_xlim(0, X_END)
    ax.set_ylim(0, nl)
    ax.grid(False)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(S.AXIS)
    ax.set_yticks([])
    xpx = (W - left - right) / X_END          # slide px per x unit
    ypx = (H - top - bottom) / nl             # slide px per lane

    # day grid, idle days and the folded gap (labels may run across the grey bands)
    for d, x0, w, ndays in SEGS:
        if ndays > 1 or d not in ACTIVE_W:
            ax.add_patch(Rectangle((x0, 0), w, nl, facecolor=S.PAPER2, edgecolor="none", zorder=0))
        else:
            ax.axvline(x0, color=S.GRID, lw=px(1.5), zorder=0.5)
            ax.axvline(x0 + w, color=S.GRID, lw=px(1.5), zorder=0.5)
    for i in range(1, nl):
        ax.axhline(i, color=S.GRID, lw=px(1.5), zorder=0.5)
    ticks = [(x0 + w / 2, f"{d:%b} {d.day}") for d, x0, w, n in SEGS if d in ACTIVE_W]
    gap = [(x0 + w / 2) for d, x0, w, n in SEGS if n > 1][0]
    last = GAP[1] - timedelta(days=1)
    ticks.append((gap, f"no commits\n{GAP[0]:%b} {GAP[0].day}\u2013{last:%b} {last.day}"))
    ticks.sort()
    ax.set_xticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=fs("tick"))
    for lab in ax.get_xticklabels():
        if lab.get_text().startswith("no commits"):
            lab.set_fontsize(fs("small"))
            lab.set_linespacing(1.0)
    ax.tick_params(axis="x", length=0, pad=px(10))
    fig.text(14 / W, 8 / H, "Days not to scale;\ngrey = no commits", ha="left", va="bottom",
             fontsize=fs("small"), color=S.TEXT2, linespacing=1.1)

    # lane names
    for i, name in enumerate(LANES):
        ax.annotate(name, xy=(0, nl - i - 0.5), xycoords=("axes fraction", "data"), xytext=(-px(14), 0),
                    textcoords="offset points", ha="right", va="center", fontsize=fs("label"),
                    color=S.TEXT, fontweight="semibold")

    # milestones: marker + label, greedy rows inside each lane, labels flip left near the right edge
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    rows_y = {0: 0.21, 1: 0.50, 2: 0.79}      # fraction down from the lane top
    placed = defaultdict(list)                # (lane, row) -> [(x0_px, x1_px)]
    log = []
    for lane, when, label, commit in sorted(EVENTS, key=lambda e: (e[0], e[1])):
        x = tx(T(when))
        top_y = nl - lane
        t = ax.text(0, 0, label, fontsize=fs("note"), color=S.TEXT)
        wpx = t.get_window_extent(rend).width / fig.dpi * 100      # slide px
        t.remove()
        xp = x * xpx
        best = None
        for row in rows_y:
            for side in ("right", "left"):
                a, b = (xp - 9, xp + 14 + wpx) if side == "right" else (xp - 14 - wpx, xp + 9)
                if a < -40 or b > X_END * xpx + 6:
                    continue
                clash = any(not (b + 12 < c or a > d + 12) for c, d in placed[(lane, row)])
                if not clash:
                    best = (row, side, a, b)
                    break
            if best:
                break
        if best is None:
            raise RuntimeError(f"timeline: no room for '{label}' in lane {lane}")
        row, side, a, b = best
        placed[(lane, row)].append((a, b))
        y = top_y - rows_y[row]
        ax.scatter([x], [y], s=px(13) ** 2, color=S.TEXT2, edgecolor=S.PAPER, linewidths=px(2), zorder=4)
        dx = px(12) if side == "right" else -px(12)
        ax.annotate(label, xy=(x, y), xytext=(dx, 0), textcoords="offset points", va="center",
                    ha="left" if side == "right" else "right", fontsize=fs("note"), color=S.TEXT, zorder=5)
        log.append(dict(lane=LANES[lane], time=when, label=label, commit=commit,
                        time_source="first run log" if label in RUN_TIME_EVENTS else "commit",
                        row=row, side=side))

    # real-robot sessions: one column per day, height = runs logged that day
    lane = LANES.index("Real-robot runs")
    base = nl - lane - 1 + 0.08
    real = runs[runs.env == "real"]
    per_day = real.groupby(real.datetime.dt.date)
    max_n = per_day.size().max()
    hmax = 0.62
    bw = 26 / xpx                              # 26 slide px wide (incl. the 2 px gaps)
    for day, g in per_day:
        kept, removed = int(g.in_repo.sum()), int((~g.in_repo).sum())
        mid = g.datetime.min() + (g.datetime.max() - g.datetime.min()) / 2
        x = tx(datetime.combine(day, datetime.min.time()) + timedelta(hours=mid.hour, minutes=mid.minute))
        h = hmax * kept / max_n
        ax.add_patch(Rectangle((x - bw / 2, base), bw, h, facecolor=S.TEXT2, edgecolor="none", zorder=3))
        if not removed:
            ax.annotate(f"{kept}", xy=(x, base + h), xytext=(0, px(5)), textcoords="offset points",
                        ha="center", va="bottom", fontsize=fs("note"), color=S.TEXT)
            continue
        # Dec 8: the 20 uneven-ground runs that were logged and later deleted, as a hollow box on top
        h2 = hmax * removed / max_n
        ax.add_patch(Rectangle((x - bw / 2 + 0.004, base + h + 0.012), bw - 0.008, h2 - 0.012,
                               facecolor="none", edgecolor=S.TEXT2, lw=px(2), zorder=3))
        ax.annotate(f"{kept}", xy=(x - bw / 2, base + h), xytext=(-px(8), 0), textcoords="offset points",
                    ha="right", va="top", fontsize=fs("note"), color=S.TEXT)
        ax.annotate(f"+ {removed} logged,\nlater deleted", xy=(x + bw / 2, base + h + h2 / 2 + 0.006),
                    xytext=(px(8), 0), textcoords="offset points", ha="left", va="center",
                    fontsize=fs("note"), color=S.TEXT2, linespacing=1.0)
    pd.DataFrame(log).to_csv(S.DATA / f"{PREFIX}_timeline_events.csv", index=False)
    return S.save(fig, f"{PREFIX}_timeline")


# ====================================================================== figure: runs per session
SESSION_COLS = [  # (floor/speed group, day, logged run still in the repo?)
    ("nominal", "2026-11-19", True), ("nominal", "2026-11-23", True), ("nominal", "2026-11-24", True),
    ("nominal", "2026-12-06", True), ("nominal", "2026-12-07", True), ("nominal", "2026-12-08", True),
    ("slow", "2026-12-08", True), ("slow", "2026-12-09", True),
    ("uneven", "2026-12-08", False), ("uneven", "2026-12-09", True)]
GROUP_LABEL = {"nominal": "Full-speed paths\nflat floor", "slow": "Slow paths\nflat floor",
               "uneven": "Slow paths\nuneven floor"}
PATH_ROWS = ["eight", "star, full size", "star, half size", "round star", "sine", "spiral"]


def path_row(traj: str, ref_s: float) -> str:
    """Path shape of a run. figure8_004 / random_004 were renamed eight / star on Nov 22 (1f13831);
    the star was halved on Dec 6 17:31 (bdfc633): full size = 74.7 s reference, half size = 42.4 s
    (61.8 s slow). Slow versions (*_slow) are the same shapes at a lower speed."""
    t = traj.replace("_slow", "")
    if t == "figure8_004":
        return "eight"
    if t == "random_004" or (t == "star" and ref_s > 70):
        return "star, full size"
    return {"star": "star, half size", "star_round": "round star"}.get(t, t)


def session_table(runs: pd.DataFrame) -> pd.DataFrame:
    real = runs[runs.env == "real"].copy()
    real["day"] = real.datetime.dt.strftime("%Y-%m-%d")
    real["path"] = [path_row(t, r) for t, r in zip(real.trajectory, real.ref_s)]
    rows = []
    for grp, day, kept in SESSION_COLS:
        g = real[(real.day == day) & (real.condition == grp) & (real.in_repo == kept)]
        assert len(g), (grp, day)
        rows.append(dict(group=grp, day=day, in_repo=kept, runs=len(g),
                         first=f"{g.datetime.min():%H:%M}", last=f"{g.datetime.max():%H:%M}",
                         drive_min=round(g.run_s.sum() / 60, 1),
                         goal_reached=int((g.end_reason == "goal reached").sum()),
                         controllers=g.controller.nunique(), median_rms_cm=round(g.rms_cm.median(), 2),
                         **{f"fam_{f}": int((g.family == f).sum()) for f in S.FAMILY_ORDER},
                         **{f"path_{p}": int((g.path == p).sum()) for p in PATH_ROWS}))
    df = pd.DataFrame(rows)
    assert df.runs.sum() == len(real)
    return df


def fig_runs_by_session(sess: pd.DataFrame):
    W, H = 1664, 720
    fig = plt.figure(figsize=(W / 100, H / 100))
    left, right = 262, 14
    bars_top, bars_h = 92, 286          # px from the top
    mat_top, row_h = 448, 44
    axb = fig.add_axes([left / W, 1 - (bars_top + bars_h) / H, (W - left - right) / W, bars_h / H])
    axm = fig.add_axes([left / W, 1 - (mat_top + row_h * len(PATH_ROWS)) / H, (W - left - right) / W,
                        row_h * len(PATH_ROWS) / H])
    groups = [g for g, _, _ in SESSION_COLS]
    xs, x, prev = [], 0.0, None
    for g in groups:
        if prev is not None and g != prev:
            x += 0.55
        xs.append(x)
        x += 1
        prev = g
    xlim = (-0.6, xs[-1] + 0.6)
    ymax = 74
    for ax in (axb, axm):
        ax.set_xlim(*xlim)
        ax.grid(False)
    axb.set_ylim(0, ymax)
    axb.set_yticks([0, 20, 40])
    axb.grid(True, axis="y")
    axb.spines["left"].set_visible(False)
    axb.tick_params(axis="y", length=0, pad=px(10))
    axb.set_ylabel("Runs", labelpad=px(12))
    bw = 0.56
    for xi, r in zip(xs, sess.to_dict("records")):
        y0 = 0.0
        if r["in_repo"]:
            for f in S.FAMILY_ORDER:
                n = r[f"fam_{f}"]
                if n:
                    axb.add_patch(Rectangle((xi - bw / 2, y0), bw, n, facecolor=S.FAMILIES[f]["color"],
                                            edgecolor=S.PAPER, lw=px(2), zorder=3))
                    y0 += n
        else:   # logged on Dec 8, committed and deleted on Dec 9: all Lab 8
            assert r["fam_lab8"] == r["runs"]
            axb.add_patch(Rectangle((xi - bw / 2 + 0.02, 0), bw - 0.04, r["runs"] - 0.35, facecolor=S.PAPER,
                                    edgecolor=S.FAMILIES["lab8"]["color"], lw=px(2.5), ls=(0, (3, 2)),
                                    zorder=3))
            y0 = r["runs"]
        axb.annotate(f"{r['runs']}", xy=(xi, y0), xytext=(0, px(6)), textcoords="offset points",
                     ha="center", va="bottom", fontsize=fs("note"), color=S.TEXT)
    labels = [f"{datetime.strptime(d, '%Y-%m-%d'):%b} {int(d[-2:])}" for _, d, _ in SESSION_COLS]
    axb.set_xticks(xs, labels)
    axb.tick_params(axis="x", length=0, pad=px(10))
    # floor / speed groups: separators through both panels + a label at the top of each group
    starts = [i for i, g in enumerate(groups) if i == 0 or g != groups[i - 1]]
    for i in starts[1:]:
        xsep = (xs[i - 1] + xs[i]) / 2
        for ax in (axb, axm):
            ax.axvline(xsep, color=S.AXIS, lw=px(1.5), ls=(0, (4, 3)), zorder=1)
    for i in starts:
        axb.text(xs[i] - 0.45, ymax * 0.985, GROUP_LABEL[groups[i]], ha="left", va="top",
                 fontsize=fs("note"), color=S.TEXT2, linespacing=1.1)
    # path matrix: runs per path shape and session
    axm.set_ylim(len(PATH_ROWS), 0)
    axm.set_yticks([i + 0.5 for i in range(len(PATH_ROWS))], PATH_ROWS)
    axm.set_xticks([])
    axm.tick_params(axis="y", length=0, pad=px(12))
    for s in ("left", "bottom"):
        axm.spines[s].set_visible(False)
    for i in range(1, len(PATH_ROWS)):
        axm.axhline(i, color=S.GRID, lw=px(1.5), zorder=0.5)
    for xi, r in zip(xs, sess.to_dict("records")):
        for j, p in enumerate(PATH_ROWS):
            n = r[f"path_{p}"]
            if not n:
                continue
            axm.text(xi, j + 0.5, f"{n}", ha="center", va="center", fontsize=fs("note"),
                     color=S.TEXT if r["in_repo"] else S.TEXT2,
                     fontstyle="normal" if r["in_repo"] else "italic")
    axm.set_ylabel("Runs per path", labelpad=px(12))
    # legend: families + the deleted batch
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=S.FAMILIES[f]["color"], edgecolor="none", label=S.FAMILIES[f]["label"])
               for f in S.FAMILY_ORDER]
    handles.append(Patch(facecolor=S.PAPER, edgecolor=S.FAMILIES["lab8"]["color"], lw=px(2.5), ls=(0, (3, 2)),
                         label="logged, later deleted (Lab 8)"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left / W - 0.004, 1 - 14 / H), ncol=6,
               frameon=False, handlelength=1.1, handleheight=1.1, columnspacing=1.4, handletextpad=0.5,
               borderaxespad=0)
    return S.save(fig, f"{PREFIX}_runs_by_session")


# ====================================================================== figure: code size by subsystem
def fig_scope(loc: pd.DataFrame):
    W, H = 800, 720
    fig = plt.figure(figsize=(W / 100, H / 100))
    left, right, top, bottom = 292, 84, 14, 206
    ax = fig.add_axes([left / W, bottom / H, (W - left - right) / W, (H - top - bottom) / H])
    code = (loc[loc.kind == "code"].groupby("subsystem")
            .agg(files=("path", "size"), nonblank=("nonblank", "sum"))
            .sort_values("nonblank", ascending=False))
    docs = loc[loc.kind == "docs"]
    rows = [(name, int(r.files), int(r.nonblank), True) for name, r in code.iterrows()]
    rows.append(("Docs (Markdown)", len(docs), int(docs.nonblank.sum()), False))
    ys = list(range(len(rows) - 1)) + [len(rows) - 1 + 0.45]
    ax.set_ylim(ys[-1] + 0.6, -0.6)
    xmax = 1300
    ax.set_xlim(0, xmax)
    S.clean_axes(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks([0, 500, 1000])
    ax.tick_params(axis="x", length=0, pad=px(8))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Non-blank lines (comments included)", labelpad=px(10))
    ppu = (H - top - bottom) / (ys[-1] + 1.2)          # slide px per row unit
    bh = 24 / ppu
    for y, (name, nfiles, n, is_code) in zip(ys, rows):
        if is_code:
            ax.barh(y, n, height=bh, color=S.TEXT2, edgecolor="none", zorder=3)
        else:
            ax.barh(y, n, height=bh - 2 / ppu, color=S.PAPER, edgecolor=S.TEXT2, lw=px(2), zorder=3)
        ax.annotate(f"{n:,}", xy=(n, y), xytext=(px(8), 0), textcoords="offset points", ha="left",
                    va="center", fontsize=fs("note"), color=S.TEXT)
        ax.annotate(name, xy=(0, y), xytext=(-px(14), px(3)), textcoords="offset points", ha="right",
                    va="bottom", fontsize=fs("note"), color=S.TEXT)
        ax.annotate(f"{nfiles} files", xy=(0, y), xytext=(-px(14), -px(3)), textcoords="offset points",
                    ha="right", va="top", fontsize=fs("small"), color=S.TEXT2)
    ax.axhline((ys[-2] + ys[-1]) / 2, color=S.AXIS, lw=px(1.5), zorder=2, xmin=-0.6, clip_on=False)
    tot = int(code.nonblank.sum())
    note = (f"Code: {tot:,} non-blank lines in {int(code.files.sum())} files at {GIT_HEAD} (Dec 9).\n"
            f"Not counted: run logs, results, policies and the\n"
            f"class Lab 8 planner copied in ({int(loc[loc.kind.str.startswith('class')].nonblank.sum())} lines).")
    fig.text(14 / W, 10 / H, note, ha="left", va="bottom", fontsize=fs("small"), color=S.TEXT2, linespacing=1.2)
    return S.save(fig, f"{PREFIX}_scope")


# ====================================================================== figure: data and effort in numbers
def fig_data_scope(tiles: list[tuple[str, str]]):
    from matplotlib.patches import FancyBboxPatch
    W, H = 800, 720
    fig = plt.figure(figsize=(W / 100, H / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    ncol, nrow, gap, m = 2, 4, 12, 4
    tw = (W - 2 * m - (ncol - 1) * gap) / ncol
    th = (H - 2 * m - (nrow - 1) * gap) / nrow
    assert len(tiles) == ncol * nrow
    for k, (big, label) in enumerate(tiles):
        r, c = divmod(k, ncol)
        x0, y0 = m + c * (tw + gap), m + r * (th + gap)
        ax.add_patch(FancyBboxPatch((x0, y0), tw, th, boxstyle="round,pad=0,rounding_size=14",
                                    facecolor=S.CARD, edgecolor=S.GRID, lw=px(1.5)))
        ax.text(x0 + 22, y0 + 18, big, ha="left", va="top", fontsize=S.pt(50), color=S.TEXT,
                fontweight="semibold")
        ax.text(x0 + 22, y0 + th - 16, label, ha="left", va="bottom", fontsize=fs("small"), color=S.TEXT2,
                linespacing=1.2)
    return S.save(fig, f"{PREFIX}_data_scope")


# ====================================================================== figure: code growth
CODE_MAP_HISTORIC = {"sim/export_trajectories.py": 0, "sim/view_trajectory.py": 0}   # removed before the head


def growth_table() -> pd.DataFrame:
    """Non-blank lines of code and docs at every first-parent commit of GIT_HEAD, plus the
    UevenTerrain branch commit (ab62965) that was developed in parallel and merged in 338e6a2."""
    revs = git("log", "--first-parent", "--reverse", "--format=%h %ad", "--date=format:%Y-%m-%d %H:%M",
               GIT_HEAD).splitlines()
    revs = [(r.split(" ", 1)[0], r.split(" ", 1)[1], "terrain (first parent)") for r in revs]
    revs.append(("ab62965", "2026-12-05 03:16", "UevenTerrain branch"))
    rows = []
    for h, when, line in revs:
        code = docs = 0
        for path in git("ls-tree", "-r", "--name-only", h).split("\n"):
            if path in DOCS:
                kind = "docs"
            elif path in CODE_MAP or path in CODE_MAP_HISTORIC:
                kind = "code"
            else:
                continue
            n = sum(1 for ln in git_blob(f"{h}:{path}").decode("utf-8", "replace").splitlines() if ln.strip())
            if kind == "code":
                code += n
            else:
                docs += n
        rows.append(dict(commit=h, datetime=when, line=line, code_nonblank=code, docs_nonblank=docs))
    return pd.DataFrame(rows)


def fig_growth(gr: pd.DataFrame):
    W, H = 800, 720
    fig, ax = S.new_fig(W, H)
    fp = gr[gr.line.str.startswith("terrain")].copy()
    br = gr[gr.line == "UevenTerrain branch"]
    fp["t"] = pd.to_datetime(fp.datetime)
    t_end = datetime(2026, 12, 10)
    ax.add_patch(Rectangle((GAP[0], 0), GAP[1] - GAP[0], 8000, facecolor=S.PAPER2, edgecolor="none", zorder=0))
    ax.text(GAP[0] + (GAP[1] - GAP[0]) / 2, 7600, "no commits\non the main line", ha="center", va="top",
            fontsize=fs("small"), color=S.TEXT2, linespacing=1.1)
    for col, ls, name in [("code_nonblank", "-", "code"), ("docs_nonblank", (0, (4, 3)), "docs (Markdown)")]:
        xs = list(fp.t) + [t_end]
        ys = list(fp[col]) + [fp[col].iloc[-1]]
        ax.step(xs, ys, where="post", color=S.TEXT2 if name == "code" else S.REF, lw=px(3), ls=ls, zorder=3)
        ax.annotate(f"{name}\n{fp[col].iloc[-1]:,}", xy=(t_end, ys[-1]), xytext=(-px(4), px(8)),
                    textcoords="offset points", ha="right", va="bottom", fontsize=fs("note"), color=S.TEXT,
                    linespacing=1.1)
    # no surface ring: commits minutes apart overlap, and rings would cut them into crescents that
    # look like the hollow terrain-branch marker
    ax.scatter(fp.t, fp.code_nonblank, s=px(9) ** 2, color=S.TEXT2, edgecolor="none", zorder=4)
    # the parallel branch: its one content commit, merged on Dec 9
    b = br.iloc[0]
    tb = pd.to_datetime(b.datetime)
    merge = fp[fp.commit == "338e6a2"].iloc[0]
    ax.scatter([tb], [b.code_nonblank], s=px(11) ** 2, facecolor=S.PAPER, edgecolor=S.TEXT2, linewidths=px(2.5),
               zorder=4)
    ax.plot([tb, merge.t], [b.code_nonblank, merge.code_nonblank], color=S.TEXT2, lw=px(2), ls=(0, (2, 2)),
            zorder=2)
    before = fp[fp.t < merge.t].code_nonblank.iloc[-1]
    ax.annotate(f"terrain branch\n(Dec 5), merged\nDec 9: +{merge.code_nonblank - before:,} lines",
                xy=(tb, b.code_nonblank), xytext=(-px(10), px(4)), textcoords="offset points", ha="right",
                va="bottom", fontsize=fs("small"), color=S.TEXT2, linespacing=1.1)
    ax.set_ylim(0, 8000)
    ax.set_xlim(datetime(2026, 11, 18, 12), t_end)
    ticks = [datetime(2026, 11, 19), datetime(2026, 11, 24), datetime(2026, 11, 29), datetime(2026, 12, 4),
             datetime(2026, 12, 9)]
    ax.set_xticks(ticks, [f"{d:%b} {d.day}" for d in ticks])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    S.clean_axes(ax, "y")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_ylabel("Non-blank lines")
    return S.save(fig, f"{PREFIX}_growth")


# ====================================================================== figure: the repo's own tests
PARITY_GROUPS = [   # (group title, [(check name in history_tests.csv, row label)])
    ("Commands, ROS node code (NumPy) vs simulator code (JAX): m/s, rad/s", [
        ("Lab 8 controller", "Lab 8"),
        ("Lab 8 + integral + IMU feed-forward", "Lab 8 + IMU feed-forward"),
        ("its default gains = class Lab 8", "at default gains vs plain Lab 8"),
        ("Pure pursuit", "Pure pursuit"),
        ("Pure pursuit + IMU feed-forward", "Pure pursuit + IMU feed-forward"),
        ("its default gains = pure pursuit", "at default gains vs plain PP"),
        ("Tip guard (braking limiter)", "Tip guard"),
        ("RL policy: pure and residual", "RL policies (pure, residual)"),
        ("RL policy, terrain obs. (IMU, odom)", "RL policy, terrain inputs"),
        ("Residual on pure pursuit, node class", "RL + PP, node policy class")]),
    ("Shared tables, node vs simulator: m, m/s, rad (gravity: unit vector)", [
        ("IMU gravity direction (node vs sim)", "IMU gravity direction"),
        ("Reference look-ahead (4 paths)", "Reference look-ahead, 4 paths"),
        ("Centre path for pure pursuit (4 paths)", "Pure-pursuit centre path, 4 paths")]),
    ("Whole ROS node vs simulator, RMS tracking error: cm", [
        ("Whole node vs sim: 13 flat controllers", "13 controllers \u00d7 4 paths"),
        ("Whole node vs sim: 4 terrain controllers", "4 terrain controllers \u00d7 4 paths")]),
]
ARTAG_GROUPS = [
    ("Lab camera, 640 x 480", [("Lab camera 640x480: median", "median"),
                               ("Lab camera 640x480: 95th percentile", "95th percentile")]),
    ("Camera on top, 1280 x 720", [("Top camera 1280x720: median", "median"),
                                   ("Top camera 1280x720: 95th percentile", "95th percentile")]),
    ("Fused with odometry, 60 s", [("Fused with odometry: RMS", "RMS"), ("Fused with odometry: max", "max")]),
]
ZERO_X = 1e-18          # identical outputs are drawn in a "0" column left of the log axis


def _rows_axes(fig, W, H, x0, x1, y0, n):
    ax = fig.add_axes([x0 / W, 1 - y0[1] / H, (x1 - x0) / W, (y0[1] - y0[0]) / H])
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    return ax


def fig_tests(tests: pd.DataFrame):
    W, H = 1664, 720
    fig = plt.figure(figsize=(W / 100, H / 100))
    by = {r.check: r for r in tests.itertuples()}
    dot = dict(s=px(13) ** 2, color=S.TEXT, edgecolor=S.PAPER, linewidths=px(2), zorder=4)
    tick = dict(marker="|", s=px(26) ** 2, color=S.REF, linewidths=px(3.5), zorder=3)

    # ---- left: parity checks on a log axis
    lines = []
    for title, rows in PARITY_GROUPS:
        lines.append(("h", title, None))
        lines += [("r", label, by[check]) for check, label in rows]
    top, bot = 64, 640
    ax = _rows_axes(fig, W, H, 430, 1000, (top, bot), len(lines))
    ax.set_xscale("log")
    ax.set_xlim(2e-19, 1.0)
    for k, (kind, text, r) in enumerate(lines):
        if kind == "h":
            ax.annotate(text, xy=(0, k), xycoords=("axes fraction", "data"), xytext=(-px(410), 0),
                        textcoords="offset points", ha="left", va="center", fontsize=fs("small"),
                        color=S.TEXT, fontweight="semibold", zorder=6,
                        bbox=dict(boxstyle="square,pad=0.15", facecolor=S.PAPER, edgecolor="none"))
            continue
        ax.annotate(text, xy=(0, k), xycoords=("axes fraction", "data"), xytext=(-px(12), 0),
                    textcoords="offset points", ha="right", va="center", fontsize=fs("small"), color=S.TEXT2)
        ax.scatter([r.tol], [k], **tick)
        ax.scatter([r.value if r.value > 0 else ZERO_X], [k], **dot)
    dec = [1e-15, 1e-12, 1e-9, 1e-6, 1e-3]
    for d in dec:
        ax.axvline(d, color=S.GRID, lw=px(1.5), zorder=0.5)
    ax.axvline(ZERO_X, color=S.GRID, lw=px(1.5), zorder=0.5)
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    ax.set_xticks([ZERO_X] + dec, ["0"] + [f"10{str(int(np.log10(d))).translate(sup)}" for d in dec])
    ax.minorticks_off()
    ax.tick_params(axis="x", length=0, pad=px(8))
    # axis break between the "0" column and the log axis
    for xb in (6e-18, 9e-18):
        ax.plot([xb / 1.25, xb * 1.25], [len(lines) - 0.5 + 0.18, len(lines) - 0.5 - 0.18], color=S.AXIS,
                lw=px(2), clip_on=False, zorder=5)
    ax.set_xlabel("Largest difference found (unit in the group title)", labelpad=px(8))

    # ---- right: AR-tag localisation and fusion on synthetic images, linear cm
    lines2 = []
    for title, rows in ARTAG_GROUPS:
        lines2.append(("h", title, None))
        lines2 += [("r", label, by[check]) for check, label in rows]
    top2, bot2 = 64, 64 + 36 * len(lines2)
    ax2 = _rows_axes(fig, W, H, 1300, 1648, (top2, bot2), len(lines2))
    ax2.set_xlim(0, 12)
    ax2.set_xticks([0, 5, 10])
    for v in (5, 10):
        ax2.axvline(v, color=S.GRID, lw=px(1.5), zorder=0.5)
    ax2.tick_params(axis="x", length=0, pad=px(8))
    ax2.set_xlabel("Position error, cm", labelpad=px(8))
    for k, (kind, text, r) in enumerate(lines2):
        if kind == "h":
            ax2.annotate(text, xy=(0, k), xycoords=("axes fraction", "data"), xytext=(-px(236), 0),
                         textcoords="offset points", ha="left", va="center", fontsize=fs("small"),
                         color=S.TEXT, fontweight="semibold")
            continue
        ax2.annotate(text, xy=(0, k), xycoords=("axes fraction", "data"), xytext=(-px(12), 0),
                     textcoords="offset points", ha="right", va="center", fontsize=fs("small"), color=S.TEXT2)
        ax2.scatter([r.tol], [k], **tick)
        ax2.scatter([r.value], [k], **dot)
    odo = by["Odometry alone after 60 s (context)"].value
    out = by["Outliers rejected / injected"]
    yaw = [by[f"{c}: yaw 95th percentile"].value for c in ("Lab camera 640x480", "Top camera 1280x720")]
    seen = [int(by[f"{c}: median"].cases) for c in ("Lab camera 640x480", "Top camera 1280x720")]
    # test_artag.py: part 1 renders tag images (+ pixel noise); part 2 (fusion) feeds simulated
    # odometry (3 % scale error, 0.0001 rad per 20 ms = 0.3 deg/s yaw drift) and simulated tag
    # fixes (truth + noise, 10 Hz, 30 % dropouts, 120 ms late, 5 % wild outliers): no images
    note = (f"Cameras: synthetic images (rendered tags + noise),\n"
            f"60 random poses each, tags seen in {seen[0]} / {seen[1]}.\n"
            f"Yaw 95th percentile {yaw[0]:.1f}° and {yaw[1]:.1f}° (limit 4°).\n"
            f"Fusion: simulated odometry (3 % scale, 0.3°/s drift)\n"
            f"+ simulated tag fixes; odometry alone ends {odo:.1f} cm\n"
            f"off. {int(out.value)} fixes rejected ({int(out.tol)} outliers injected).")
    fig.text(1064 / W, 1 - (bot2 + 96) / H, note, ha="left", va="top", fontsize=fs("small"), color=S.TEXT2,
             linespacing=1.25)

    # ---- legend + run status
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="none", marker="o", markersize=px(13), markerfacecolor=S.TEXT,
                      markeredgecolor=S.PAPER, label="measured (largest difference or error)"),
               Line2D([], [], ls="none", marker="|", markersize=px(26), markeredgewidth=px(3.5),
                      color=S.REF, label="pass limit in the test script")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(18 / W, 1 - 8 / H), ncol=2, frameon=False,
               columnspacing=1.6, handletextpad=0.5, borderaxespad=0)
    status = tests.groupby("test").exit_code.first()
    ok = all(status == 0) and tests.pass_line.all()
    fig.text(1 - 16 / W, 1 - 14 / H, f"{len(status)} test scripts: exit code 0, all print PASS" if ok else
             "a test script FAILED", ha="right", va="top", fontsize=fs("small"), color=S.TEXT2)
    return S.save(fig, f"{PREFIX}_tests")


# ====================================================================== main
def optuna_studies() -> pd.DataFrame:
    rows = []
    for f in sorted((ROOT / "results").glob("optuna_*.md")):
        head = f.read_text().split("\n")[2]
        n = int(re.match(r"(\d+) trials", head).group(1))
        m = re.search(r"([0-9.e+]+) training steps each", head)
        rows.append(dict(study=f.name, trials=n, steps_per_trial=float(m.group(1)) if m else np.nan,
                         kind="classical gains" if "classical" in f.name else "RL settings"))
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    if "--run-tests" in sys.argv:
        run_tests()
    commits = commit_table()
    commits.to_csv(S.DATA / f"{PREFIX}_commits.csv", index=False)
    runs = run_table()
    runs.to_csv(S.DATA / f"{PREFIX}_runs.csv", index=False)
    sess = session_table(runs)
    sess.to_csv(S.DATA / f"{PREFIX}_sessions.csv", index=False)
    loc = loc_table()
    loc.to_csv(S.DATA / f"{PREFIX}_loc.csv", index=False)
    blame = blame_by_person(loc)
    blame.to_csv(S.DATA / f"{PREFIX}_blame.csv", index=False)
    growth = growth_table()
    growth.to_csv(S.DATA / f"{PREFIX}_growth.csv", index=False)
    pol = policy_history()
    pol.to_csv(S.DATA / f"{PREFIX}_policies.csv", index=False)
    bags = rosbag_table()
    bags.to_csv(S.DATA / f"{PREFIX}_rosbags.csv", index=False)
    tests = parse_tests()
    tests.to_csv(S.DATA / f"{PREFIX}_tests.csv", index=False)
    opt = optuna_studies()
    opt.to_csv(S.DATA / f"{PREFIX}_optuna_studies.csv", index=False)

    real = runs[(runs.env == "real") & runs.in_repo].copy()
    # path shape, not the logged name: figure8_004 / random_004 are eight / full-size star (renamed
    # Nov 22), and "star" means the full-size star before Dec 6 17:31 and the half-size one after
    real["path"] = [path_row(t, r) for t, r in zip(real.trajectory, real.ref_s)]
    cfg = real.groupby(["family", "variant", "path", "condition"]).size()
    deleted = runs[(runs.env == "real") & ~runs.in_repo]
    gz = runs[runs.env == "gazebo"]
    code = loc[loc.kind == "code"]
    rl_opt = opt[opt.kind == "RL settings"]
    import importlib
    sys.path.insert(0, str(ROOT / "sim"))
    dataset = importlib.import_module("tb3sim.dataset")
    n_train = 200 * len(dataset.FAMILIES)       # train_rl.py: dataset.make_bank(200, seed=2000)
    n_ref = len(list((ROOT / "trajectories").glob("*.npz")))
    facts = {
        "real_runs_in_repo": len(real), "real_runs_deleted": len(deleted),
        "real_days": real.datetime.dt.date.nunique(),
        "real_drive_min": real.run_s.sum() / 60, "deleted_drive_min": deleted.run_s.sum() / 60,
        "uneven_runs_in_repo": int((real.condition == "uneven").sum()),
        "gazebo_runs": len(gz), "gazebo_controllers": gz.family.nunique(), "gazebo_paths": gz.trajectory.nunique(),
        "policies_committed": len(pol), "policies_at_head": int((pol.at_head_as != "").sum()),
        "optuna_trials": int(opt.trials.sum()), "optuna_rl_trials": int(rl_opt.trials.sum()),
        "optuna_rl_steps": float((rl_opt.trials * rl_opt.steps_per_trial).sum()),
        "optuna_classical_trials": int(opt[opt.kind == "classical gains"].trials.sum()),
        "train_paths": n_train, "train_families": len(dataset.FAMILIES), "reference_paths": n_ref,
        "commits": len(commits), "people": commits.person.nunique(), "identities": commits.author.nunique(),
        "commits_with_ai_trailer": int(commits.ai_coauthor_trailer.sum()),
        "code_nonblank": int(code.nonblank.sum()), "code_files": len(code),
        # configuration = policy/gains identity (family + variant; v3 == _op, v4 == _smo)
        # x path shape x speed/floor (full speed, slow flat, slow uneven)
        "configs": len(cfg), "configs_single_run": int((cfg == 1).sum()),
        "configs_3plus_runs": int((cfg >= 3).sum()),
        "slow_flat_configs": int((cfg.xs("slow", level="condition") >= 1).sum()),
        "slow_flat_configs_single_run": int((cfg.xs("slow", level="condition") == 1).sum()),
        "slow_flat_configs_3plus_runs": int((cfg.xs("slow", level="condition") >= 3).sum()),
        "goal_reached": int((real.end_reason == "goal reached").sum()),
        "rosbag_min": bags.duration_s.sum() / 60, "rosbags": len(bags),
    }
    pd.DataFrame([dict(key=k, value=v) for k, v in facts.items()]).to_csv(S.DATA / f"{PREFIX}_facts.csv",
                                                                          index=False)
    f = facts
    tiles = [
        (f"{f['real_runs_in_repo']}", f"real-robot runs logged on {f['real_days']} days\n"
                                      f"(+{f['real_runs_deleted']} more logged, later deleted)"),
        (f"{f['real_drive_min']:.0f} min", "of real-robot driving in those runs\n(sum of run durations)"),
        (f"{f['uneven_runs_in_repo']}", "real runs on the uneven course\n(Dec 9, with IMU logging)"),
        (f"{f['gazebo_runs']}", f"Gazebo runs: {f['gazebo_controllers']} controllers\n\u00d7 {f['gazebo_paths']} paths (Nov 24)"),
        (f"{f['policies_committed']}", f"RL policies trained and committed\n({f['policies_at_head']} still in policies/)"),
        (f"{f['optuna_trials']}", f"Optuna trials ({f['optuna_rl_trials']} RL \u00d7 {f['optuna_rl_steps'] / f['optuna_rl_trials'] / 1e6:.0f} M steps,\n"
                                  f"{f['optuna_classical_trials']} classical gains)"),
        # trajectories/: eight, sine, spiral, star, star_round + star_full + 4 *_slow = 10 files, 5 shapes
        (f"{f['train_paths']:,}", f"training paths ({f['train_families']} families \u00d7 200)\n"
                                  f"+ {f['reference_paths']} reference paths (5 shapes)"),
        (f"{f['commits']}", f"commits, Nov 19 to Dec 9 ({f['identities']} git\nidentities, likely {f['people']} people)"),
    ]
    val = validation_table(runs, pol)
    val.to_csv(S.DATA / f"{PREFIX}_validation.csv", index=False)
    out = [fig_timeline(runs), fig_runs_by_session(sess), fig_scope(loc), fig_growth(growth),
           fig_data_scope(tiles), fig_tests(tests), fig_validation(val)]
    for p in out:
        print(p)
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in facts.items()}, indent=0))
    print(f"done in {time.time() - t0:.0f} s")



# ====================================================================== figure: where each controller was checked
VAL_ROWS = [  # (row label, family for the colour chip, run-table variant or node name, group)
    ("Lab 8", "lab8", "base", 0), ("Lab 8, Optuna-tuned", "lab8", "tuned", 0),
    ("Pure pursuit", "pp", "base", 0), ("Pure pursuit, Optuna-tuned", "pp", "tuned", 0),
    ("Pure RL", "rl", "base", 1),
    ("RL + Lab 8 v1 (Nov 24)", "rl_lab8", "v1", 2), ("RL + Lab 8 v2", "rl_lab8", "v2", 2),
    ("RL + Lab 8 _op (v3)", "rl_lab8", "op", 2), ("RL + Lab 8 _smo (v4)", "rl_lab8", "smo", 2),
    ("RL + Lab 8, Dec 9 retrain", "rl_lab8", "handset", 2), ("RL + Lab 8 v5, terrain-trained", "rl_lab8", "v5", 2),
    ("RL + PP v1 (Nov 24)", "rl_pp", "v1", 3), ("RL + PP _op (v3)", "rl_pp", "op", 3),
    ("RL + PP _smo (v4)", "rl_pp", "smo", 3), ("RL + PP, Dec 9 retrain", "rl_pp", "handset", 3),
    ("RL + PP v5, terrain-trained", "rl_pp", "v5", 3),
    ("Lab 8 + integral, terrain gains", "lab8", "lab8_int_terrain", 4),
    ("Lab 8 + IMU feed-forward", "lab8", "lab8_imu_terrain", 4),
    ("Pure pursuit, terrain gains", "pp", "pp_terrain", 4), ("Pure pursuit + IMU feed-forward", "pp", "pp_imu_terrain", 4),
    ("AR-tag pose + odometry fusion", None, "artag", 5),
]
# node names in test_node_offline.py for each row (the current file behind each name at GIT_HEAD)
NODE_NAME = {("lab8", "base"): "lab8", ("lab8", "tuned"): "lab8_tuned", ("pp", "base"): "pp",
             ("pp", "tuned"): "pp_tuned", ("rl", "base"): "rl", ("rl_lab8", "op"): "rl_lab8_op",
             ("rl_lab8", "smo"): "rl_lab8_smo", ("rl_lab8", "handset"): "rl_lab8", ("rl_lab8", "v5"): "rl_lab8_v5",
             ("rl_pp", "op"): "rl_pp_op", ("rl_pp", "smo"): "rl_pp_smo", ("rl_pp", "handset"): "rl_pp",
             ("rl_pp", "v5"): "rl_pp_v5"}
# results/classical_vs_rl.md row names (the real-like simulator: measured delay, wheel lag and 0.19 m/s cap)
REALLIKE_NAME = {("lab8", "base"): "lab8", ("lab8", "tuned"): "lab8_tuned", ("pp", "base"): "pp",
                 ("pp", "tuned"): "pp_tuned", ("rl_lab8", "handset"): "rl_lab8", ("rl_lab8", "op"): "rl_lab8_op",
                 ("rl_lab8", "smo"): "rl_lab8_smo", ("rl_pp", "handset"): "rl_pp", ("rl_pp", "op"): "rl_pp_op",
                 ("rl_pp", "smo"): "rl_pp_smo"}
REALLIKE_NAME_INV = {v: k for k, v in REALLIKE_NAME.items()}
# the same table as first written (1511975, Dec 8 10:20): rl_lab8 / rl_pp were still the Nov 24 (v1)
# files then (replaced in 338e6a2, Dec 9 12:34), _v3 / _v4 are today's _op / _smo, rl = pure RL
REALLIKE_DEC8 = "1511975"
REALLIKE_DEC8_NAME = {"lab8": ("lab8", "base"), "lab8_tuned": ("lab8", "tuned"), "pp": ("pp", "base"),
                      "pp_tuned": ("pp", "tuned"), "rl": ("rl", "base"), "rl_lab8": ("rl_lab8", "v1"),
                      "rl_lab8_v2": ("rl_lab8", "v2"), "rl_lab8_v3": ("rl_lab8", "op"),
                      "rl_lab8_v4": ("rl_lab8", "smo"), "rl_pp": ("rl_pp", "v1"), "rl_pp_v3": ("rl_pp", "op"),
                      "rl_pp_v4": ("rl_pp", "smo")}
GAZEBO_TABLE_NAME = {"Lab 8": ("lab8", "base"), "pure pursuit": ("pp", "base"), "old RL + Lab 8": ("rl_lab8", "v1"),
                     "v3 RL + Lab 8": ("rl_lab8", "op"), "v4 RL + Lab 8 (late data)": ("rl_lab8", "smo"),
                     "old RLPP": ("rl_pp", "v1"), "v3 RLPP": ("rl_pp", "op"), "v4 RLPP (late data)": ("rl_pp", "smo")}
VAL_COLS = ["MuJoCo", "Real-like\nsimulator", "Node = sim\n(repo tests)", "Gazebo", "Real robot\nflat floor",
            "Real robot\nuneven floor"]


def validation_table(runs: pd.DataFrame, pol: pd.DataFrame) -> pd.DataFrame:
    raw = (S.DATA / f"{PREFIX}_tests_raw.txt").read_text()
    node_sec = raw.split("### test_node_offline.py")[1].split("### ")[0]
    node_ok = {ln.split()[0] for ln in node_sec.splitlines() if re.match(r"\w+\s+[0-9.]+ / ", ln.strip())}
    artag_ok = "### test_artag.py  (exit code 0" in raw
    cvr = (ROOT / "results" / "classical_vs_rl.md").read_text().split("## shared test paths")[0]
    reallike = {REALLIKE_NAME_INV[n] for n in re.findall(r"^\| (\w+) \| [0-9.]+ \| [0-9.]+ \| [0-9.]+ \|", cvr, re.M)}
    # the first version of that table (1511975, Dec 8) also had pure RL, v1 and v2; the Dec 9
    # rebuild (merge 338e6a2 + 47dc762) dropped them, so read it back from git
    cvr8 = git_blob(f"{REALLIKE_DEC8}:results/classical_vs_rl.md").decode().split("## shared test paths")[0]
    reallike_dec8 = {REALLIKE_DEC8_NAME[n] for n in re.findall(r"^\| (\w+) \| [0-9.]+ \| [0-9.]+ \| [0-9.]+ \|",
                                                              cvr8, re.M)}
    gz_tables = set()
    for f in ("gazebo_v3.md", "gazebo_v4.md"):
        txt = (ROOT / "results" / f).read_text().split("**turn-command")[0]
        gz_tables |= {GAZEBO_TABLE_NAME[m] for m in re.findall(r"^\| ([^|*]+?) \| [0-9.]+ \|", txt, re.M)}
    summ = (ROOT / "SYSTEM_SUMMARY.md").read_text()
    smoke = {n for n in ("lab8_int_terrain", "lab8_imu_terrain", "pp_terrain", "pp_imu_terrain") if n in
             summ.split("Benchmark: `--smoke`")[1].split("\n\n")[1]}
    real = runs[(runs.env == "real")]
    gz = runs[runs.env == "gazebo"]
    pol_variant = {"rl_pure.npz": ("rl", "base")}
    rows = []
    for label, fam, var, grp in VAL_ROWS:
        key = (fam, var)
        rlk_src = ""
        if var == "artag":
            mj, rlk, node, gzc = "", "", "✓" if artag_ok else "", ""
            flat = unev = int((real.pose_source == "artag").sum())
            unev_del = 0
        elif var.endswith("_terrain"):
            mj = "✓" if var in smoke else ""
            rlk, gzc = "", ""
            node = "✓" if var in node_ok else ""
            flat = int(((real.controller == var) & (real.condition != "uneven")).sum())
            unev = int(((real.controller == var) & (real.condition == "uneven") & real.in_repo).sum())
            unev_del = 0
        else:
            mj = "✓"          # every policy stores its MuJoCo validation RMS; classical: results/*.md
            rlk = "✓" if (key in reallike or key in reallike_dec8) else ""
            rlk_src = ("head" if key in reallike else "Dec 8 table (1511975)") if rlk else ""
            node = "✓" if NODE_NAME.get(key) in node_ok else ""
            n_gz = int(((gz.family == fam) & (gz.variant == var)).sum())
            gzc = f"{n_gz}" if n_gz else ("✓" if key in gz_tables else "")
            sel = (real.family == fam) & (real.variant == var)
            flat = int((sel & (real.condition != "uneven")).sum())
            unev = int((sel & (real.condition == "uneven") & real.in_repo).sum())
            unev_del = int((sel & (real.condition == "uneven") & ~real.in_repo).sum())
        rows.append(dict(row=label, family=fam or "", variant=var, group=grp, mujoco=mj, reallike_sim=rlk,
                         reallike_source=rlk_src, node_vs_sim_test=node, gazebo=gzc, real_flat=flat,
                         real_uneven=unev, real_uneven_deleted=unev_del))
    df = pd.DataFrame(rows)
    assert df.real_flat.sum() + df.real_uneven.sum() == int(real.in_repo.sum()), "every real run in one row"
    assert df.real_uneven_deleted.sum() == int((~real.in_repo).sum())
    assert (df.gazebo.isin(["4"])).sum() == 5 and len(pol) == 12
    return df


def fig_validation(val: pd.DataFrame):
    W, H = 1664, 720
    fig = plt.figure(figsize=(W / 100, H / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    x_lab, x0, x1 = 54, 560, 1650
    cw = (x1 - x0) / len(VAL_COLS)
    head_y, top = 10, 80
    foot, gap = 112, 6
    n = len(val)
    ngap = val.group.nunique() - 1
    rh = (H - top - foot - ngap * gap) / n
    # real-robot columns sit on a light band
    ax.add_patch(Rectangle((x0 + 4 * cw + 6, top - 78), 2 * cw - 6, H - foot - top + 78 + 2, facecolor=S.PAPER2,
                           edgecolor="none", zorder=0))
    for j, name in enumerate(VAL_COLS):
        ax.text(x0 + (j + 0.5) * cw, head_y, name, ha="center", va="top", fontsize=fs("small"), color=S.TEXT,
                fontweight="semibold", linespacing=1.1)
    y = top
    prev = None
    for r in val.itertuples():
        if prev is not None and r.group != prev:
            ax.plot([x_lab - 30, x1], [y + gap / 2, y + gap / 2], color=S.GRID, lw=px(1.5), zorder=1)
            y += gap
        yc = y + rh / 2
        if r.family:
            ax.add_patch(Rectangle((x_lab - 30, yc - 8), 16, 16, facecolor=S.FAMILIES[r.family]["color"],
                                   edgecolor="none", zorder=2))
        ax.text(x_lab, yc, r.row, ha="left", va="center", fontsize=fs("small"), color=S.TEXT)
        cells = [r.mujoco, r.reallike_sim, r.node_vs_sim_test, r.gazebo,
                 f"{r.real_flat}" if r.real_flat else "",
                 (f"{r.real_uneven}" if r.real_uneven else "") + (f" (+{r.real_uneven_deleted})"
                                                                  if r.real_uneven_deleted else "")]
        for j, c in enumerate(cells):
            ax.text(x0 + (j + 0.5) * cw, yc, c if c else "–", ha="center", va="center",
                    fontsize=fs("small"), color=S.TEXT if c else S.REF)
        y += rh
        prev = r.group
    dec8 = ", ".join(val[val.reallike_source.str.startswith("Dec 8")].row.str.split(",").str[0]
                     .str.replace(r" \(Nov 24\)", "", regex=True))
    assert dec8 == "Pure RL, RL + Lab 8 v1, RL + Lab 8 v2, RL + PP v1", dec8
    note = ("\u2713 = result in the repo or its git history. MuJoCo: validation RMS stored in each policy file; "
            "terrain rows: short smoke runs only.\n"
            "Real-like \u2713 for pure RL, v1 and v2: first version of results/classical_vs_rl.md (Dec 8). "
            "Gazebo \u2713: results tables, no logs.\n"
            "AR tags: synthetic images only. Numbers = logged runs; (+20) = Lab 8 runs logged on Dec 8 on the "
            "uneven floor, later deleted.")
    ax.text(x_lab - 30, H - 6, note, ha="left", va="bottom", fontsize=fs("small"), color=S.TEXT2, linespacing=1.2)
    return S.save(fig, f"{PREFIX}_validation")


if __name__ == "__main__":
    main()
