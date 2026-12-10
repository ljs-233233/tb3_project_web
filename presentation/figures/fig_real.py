#!/usr/bin/env python3
"""Real-robot results (domain 'real'): run table, summary tables and figures.

    python3 presentation/figures/fig_real.py

Reads only repo files: runs/{gazebo,real,slower_real,slow_uneven,ros}/*.json|csv,
runs/real_*/ (rosbag2 .db3), trajectories/*.npz and results/*.md. Writes
presentation/data/real_*.csv, presentation/out/real_*.png and real_manifest.json.

Error = RMS distance of the point 0.10 m ahead of the robot from the reference, over
t <= reference duration, from the pose the controller used (wheel odometry), via
S.load_run(); it reproduces every run's logged offset_point_rms_err_cm.
"""
from __future__ import annotations

import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = S.ROOT
RESULTS = ROOT / "results"
FOLDERS = ["gazebo", "real", "slower_real", "slow_uneven", "ros"]
GAZEBO_DATE = "2026-11-24"          # runs/gazebo logs carry no time stamp; commit 9198585 (Nov 24)
MANIFEST: list[dict] = []

# Lab 8 star_slow run logged into runs/real on Dec 9 20:23: its IMU (pitch > 5 deg for 6% of the
# run, max 7.9 deg) matches the 39 uneven-terrain runs (3-21%, 6.0-8.7 deg), not the 11 flat
# runs with IMU data (0%, <= 4.8 deg), and runs/slow_uneven has no plain Lab 8 star_slow run.
UNEVEN_BY_IMU = {"star_slow_lab8_20261209-202305"}
# Three Lab 8 sine_slow runs in runs/slower_real (Dec 8 15:35-15:37) were committed together with a
# 20-run Lab 8 sine_slow session on uneven terrain that started minutes later (15:40, folder
# runs/slower_real_uneven, added in cea76c5 and deleted in 8e3f3eb). Their floor is uncertain; they
# stay in the flat set (where they were filed) but are flagged.
FLOOR_UNCERTAIN = {"sine_slow_lab8_20261208-153502", "sine_slow_lab8_20261208-153617",
                   "sine_slow_lab8_20261208-153730"}


# ============================================================== run table
def shape_of(traj: str, ref_s: float):
    """(shape, speed, star_size) of a logged trajectory name."""
    if traj == "figure8_004":                  # Nov 19 name of `eight` (commit 1f13831; identical path)
        return "eight", "nominal", "NA"
    if traj == "random_004":                   # Nov 19 name of the full-size star (= star_full)
        return "star", "nominal", "full"
    speed = "slow" if traj.endswith("_slow") else "nominal"
    base = traj[:-5] if speed == "slow" else traj
    if base == "star":
        size = "full" if ref_s > 60 and speed == "nominal" else "half"
    elif base == "star_round":
        size = "half"
    elif base == "star_full":
        base, size = "star", "full"
    else:
        size = "NA"
    return base, speed, size


def path_of(shape: str, speed: str, size: str) -> str:
    """Physical path id: the same shape, size and timing = the same reference (star_full != star)."""
    return shape + ("_full" if size == "full" else "") + ("_slow" if speed == "slow" else "")


def ckey_of(meta: dict) -> str:
    """Controller key with the policy version resolved (rl_lab8 -> rl_lab8_v1 / rl_lab8_dec9)."""
    fam, var = meta["family"], meta["variant"]
    if fam in ("lab8", "pp"):
        return fam + ("_tuned" if var == "tuned" else "")
    if fam == "rl":
        return "rl_pure"
    return fam + {"v1": "_v1", "handset": "_dec9", "v2": "_v2", "op": "_op", "smo": "_smo", "v5": "_v5"}.get(var, "_" + var)


def to_file_frame(df: pd.DataFrame, T: dict):
    """Map odom-frame points of a run into the trajectory file's frame (start (0,0))."""
    x0, y0 = df.x_d.iloc[0], df.y_d.iloc[0]
    th0 = df.theta_d.iloc[0] - T["th"][0]
    c, s = math.cos(-th0), math.sin(-th0)

    def f(X, Y):
        X = np.asarray(X) - x0
        Y = np.asarray(Y) - y0
        return c * X - s * Y, s * X + c * Y
    return f


def turn_ratio(df: pd.DataFrame, active: np.ndarray) -> float:
    """Measured / commanded turn rate: least-squares slope of the odometry turn rate on w_cmd
    (both smoothed over 5 steps), at the lag 0-0.5 s that best correlates them."""
    t = df.t.values
    dt = np.diff(t)
    ok = dt > 1e-6
    wm = np.full(len(dt), np.nan)
    wm[ok] = np.diff(np.unwrap(df.theta.values))[ok] / dt[ok]
    wm = np.nan_to_num(wm)
    wc = df.w_cmd.values[:-1]
    k = np.ones(5) / 5
    wms, wcs = np.convolve(wm, k, "same"), np.convolve(wc, k, "same")
    a = active[:-1]
    best = (-2, np.nan)
    for lag in range(0, 11):
        n = len(wcs) - lag
        c, m = wcs[:n][a[:n]], wms[lag:][a[:n]]
        if np.sum(c * c) < 1e-9:
            continue
        r = np.corrcoef(c, m)[0, 1]
        if r > best[0]:
            best = (r, float(np.sum(c * m) / np.sum(c * c)))
    return best[1]


def build_runs() -> pd.DataFrame:
    rows = []
    for folder in FOLDERS:
        for j in sorted((S.RUNS / folder).glob("*.json")):
            d = json.loads(j.read_text())
            df = S.load_run(j.with_suffix(".csv"))
            ref_s = float(d["ref_duration_s"])
            act = (df.t <= ref_s).values
            run_id = j.stem
            when = S.parse_run_time(run_id)
            meta = S.controller_meta(d["controller"], when)
            shape, speed, size = shape_of(d["trajectory"], ref_s)
            if folder == "gazebo":
                env, robot, floor = "gazebo", "gazebo", "sim"
            elif folder == "slow_uneven" or run_id in UNEVEN_BY_IMU:
                env, robot, floor = "real_uneven", "real", "uneven"
            elif folder == "ros":
                env, robot, floor = "ros_early", "real", "flat"
            else:
                env, robot, floor = "real_flat", "real", "flat"
            note = ""
            if run_id in UNEVEN_BY_IMU:
                note = "logged in runs/real; uneven terrain inferred from IMU pitch"
            elif folder == "ros":
                note = "real robot (rosbag runs/real_lab8_figure8 has the same cmd_vel)"
            w = df.w_cmd.values[act]
            pitch = df.pitch_deg.values if "pitch_deg" in df else None
            row = dict(
                folder=folder, run_id=run_id,
                datetime=when.isoformat(sep=" ") if when else "",
                session_date=when.strftime("%Y-%m-%d") if when else GAZEBO_DATE,
                env=env, robot=robot, floor=floor, env_note=note,
                trajectory=d["trajectory"], shape=shape, speed=speed, star_size=size,
                path=path_of(shape, speed, size),
                controller=d["controller"], ckey=ckey_of(meta), family=meta["family"],
                variant=meta["variant"], label=meta["label"],
                policy_file=Path(d["policy"]).name if d.get("policy") else "",
                rms_cm=S.rms(df.err_cm.values[act]), rms_logged_cm=d["offset_point_rms_err_cm"],
                max_cm=float(df.err_cm.values[act].max()),
                final_cm=float(df.err_cm.values[-1]),
                saturated_pct=d["saturated_pct"], end_reason=d["end_reason"],
                reached_goal=d["end_reason"] == "goal reached",
                run_s=d["run_duration_s"], ref_s=ref_s,
                jitter=float(np.mean(np.abs(np.diff(w)))),
                turn_ratio=turn_ratio(df, act) if robot == "real" else np.nan,
                v_cmd_at_limit_pct=float(np.mean(np.abs(df.v_cmd.values) >= 0.2199) * 100),
                w_cmd_at_limit_pct=float(np.mean(np.abs(df.w_cmd.values) >= S.W_MAX - 1e-4) * 100),
                max_abs_pitch_deg=d.get("max_abs_pitch_deg", np.nan),
                max_abs_roll_deg=d.get("max_abs_roll_deg", np.nan),
                min_tip_margin_mm=d.get("min_tip_margin_mm", np.nan),
                imu_msgs=d.get("imu_msgs", np.nan),
                pitch_gt5_pct=float(np.mean(np.abs(pitch) > 5) * 100) if pitch is not None else np.nan,
            )
            rows.append(row)
    r = pd.DataFrame(rows)
    assert len(r) == 181, len(r)
    assert (r.rms_cm - r.rms_logged_cm).abs().max() < 1e-3
    return r


def session_of(row) -> str:
    if row.robot != "real":
        return "gazebo"
    d = row.session_date
    if d == "2026-12-09":
        return "Dec 9 uneven" if row.env == "real_uneven" else "Dec 9 flat"
    return datetime.strptime(d, "%Y-%m-%d").strftime("%b %-d")


def summary_table(r: pd.DataFrame) -> pd.DataFrame:
    # keyed by the physical path: the logged name `star` is the full-size star on Dec 6, the half-size one after
    g = (r.groupby(["env", "path", "ckey"], sort=True)
         .agg(trajectories=("trajectory", lambda s: ";".join(sorted(set(s)))), label=("label", "first"),
              family=("family", "first"), n=("rms_cm", "size"),
              median_rms_cm=("rms_cm", "median"), min_rms_cm=("rms_cm", "min"),
              max_rms_cm=("rms_cm", "max"), goal_reached=("reached_goal", "sum"),
              median_saturated_pct=("saturated_pct", "median"), median_jitter=("jitter", "median"))
         .reset_index())
    return g


# ============================================================== results/*.md
def md_tables(path: Path) -> list[dict]:
    """Every markdown table in a file: dict(heading, header, rows) (cells stripped of **)."""
    out, heading, cur = [], "", None
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith("#"):
            heading = s.lstrip("#").strip()
            continue
        if s.startswith("|"):
            cells = [c.strip().replace("**", "") for c in s.strip("|").split("|")]
            if cur is None:
                cur = dict(heading=heading, header=cells, rows=[])
            elif not all(re.fullmatch(r":?-+:?", c) for c in cells if c):
                cur["rows"].append(cells)
        else:
            if cur is not None:
                out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return out


def md_table(path: Path, heading_start: str) -> pd.DataFrame:
    for t in md_tables(path):
        if t["heading"].startswith(heading_start):
            df = pd.DataFrame(t["rows"], columns=t["header"])
            return df.set_index(t["header"][0])
    raise KeyError(f"{heading_start!r} not in {path.name}")


def num(x) -> float:
    try:
        return float(str(x).replace("**", ""))
    except ValueError:
        return np.nan


def sim_numbers() -> dict:
    """Simulation numbers the real runs are compared with (all from results/*.md)."""
    cc = md_table(RESULTS / "controllers_compare.md", "MuJoCo (MJX): RMS error per trajectory")
    gz = md_table(RESULTS / "controllers_gazebo.md", "Lab 8 vs pure pursuit vs RL in Gazebo")
    mj_rows = {"lab8": "Lab 8 (k=1)", "pp": "pure pursuit (tau=0.4, kv=4)", "rl": "pure RL",
               "rl_lab8": "RL residual on Lab 8", "rl_pp": "RL residual on pure pursuit"}
    gz_rows = {"lab8": "Lab 8 (k=1)", "pp": "pure pursuit (tau=0.4, kv=4)", "rl": "pure RL",
               "rl_lab8": "RL + Lab 8", "rl_pp": "RL + pure pursuit"}
    mujoco = {f: {s: num(cc.loc[row, s]) for s in ("eight", "star", "sine", "spiral")} for f, row in mj_rows.items()}
    gazebo = {f: {s: num(gz.loc[row, s]) for s in ("eight", "star", "sine", "spiral")} for f, row in gz_rows.items()}
    cvr = RESULTS / "classical_vs_rl.md"
    slow_mj = md_table(cvr, "slow paths (fit the real wheel speed), MuJoCo").map(num)
    slow_rl = md_table(cvr, "slow paths (fit the real wheel speed), real-like").map(num)
    v4 = md_table(RESULTS / "gazebo_v4.md", "Gazebo: Lab 8, pure pursuit, old, v3 and v4")
    return dict(mujoco=mujoco, gazebo=gazebo, slow_mujoco=slow_mj, slow_reallike=slow_rl, gazebo_v4=v4)


def gazebo_v4_split(v4: pd.DataFrame):
    """gazebo_v4.md holds two stacked tables (RMS rows, then jitter rows)."""
    idx = list(v4.index)
    i_rms, i_jit = idx.index("RMS error cm"), idx.index("turn-command jitter rad/s per step")
    rms = v4.iloc[i_rms + 1:i_jit].map(num)
    jit = v4.iloc[i_jit + 1:].map(num)
    return rms, jit


# ============================================================== drawing helpers
FAIL_KW = dict(marker="x", color=S.TEXT, linewidths=S.pt(2.6), zorder=5)


def fail_mark(ax, x, y, size_px=15):
    ax.scatter(x, y, s=S.pt(size_px) ** 2, **FAIL_KW)


def flag_uncertain(ax, xs, ys, gap=0.27):
    """Bracket + note under the FLOOR_UNCERTAIN runs of one row (log x axis, inverted y axis)."""
    if not xs:
        return
    x0, x1, yb = min(xs) / 1.1, max(xs) * 1.1, max(ys) + gap
    ax.plot([x0, x0, x1, x1], [yb - 0.08, yb, yb, yb - 0.08], color=S.TEXT2, lw=S.pt(1.4), zorder=2)
    ax.text(math.sqrt(x0 * x1), yb + 0.04, "floor uncertain", ha="center", va="top",
            fontsize=S.pt(S.FS["small"]), color=S.TEXT2)


def log_x(ax, lo, hi, ticks=(0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    tk = [t for t in ticks if lo <= t <= hi]
    ax.xaxis.set_major_locator(mticker.FixedLocator(tk))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(mticker.NullLocator())


def log_y(ax, lo, hi, ticks=(0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)):
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    tk = [t for t in ticks if lo <= t <= hi]
    ax.yaxis.set_major_locator(mticker.FixedLocator(tk))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())


def note(fig_or_ax, x, y, text, **kw):
    kw.setdefault("fontsize", S.pt(S.FS["small"]))
    kw.setdefault("color", S.TEXT2)
    kw.setdefault("ha", "left")
    kw.setdefault("va", "bottom")
    if hasattr(fig_or_ax, "transAxes"):
        kw.setdefault("transform", fig_or_ax.transAxes)
    return fig_or_ax.text(x, y, text, **kw)


def add_manifest(name, size, shows, takeaway, key_numbers, caveats, slide_use):
    MANIFEST.append(dict(file=f"presentation/out/{name}.png", size_px=size, shows=shows, takeaway=takeaway,
                         key_numbers=key_numbers, caveats=caveats, slide_use=slide_use))


SHAPE_LABEL = {"eight": "eight", "sine": "sine", "spiral": "spiral", "star": "star", "star_round": "round star"}


# ============================================================== figure 1: headline, slow paths
SLOW_ROWS = [  # (ckey, row label, real-like sim row in classical_vs_rl.md)
    ("lab8", "Lab 8", "lab8"),
    ("lab8_tuned", "Lab 8 · tuned gains", "lab8_tuned"),
    ("rl_lab8_v1", "RL+Lab 8 · v1", None),
    ("rl_lab8_dec9", "RL+Lab 8 · Dec 9", "rl_lab8"),
    ("rl_lab8_op", "RL+Lab 8 · v3 (op)", "rl_lab8_op"),
    ("rl_lab8_smo", "RL+Lab 8 · v4 (smo)", "rl_lab8_smo"),
    ("pp", "Pure pursuit", "pp"),
    ("pp_tuned", "PP · tuned gains", "pp_tuned"),
    ("rl_pp_v1", "RL+PP · v1", None),
    ("rl_pp_dec9", "RL+PP · Dec 9", "rl_pp"),
    ("rl_pp_op", "RL+PP · v3 (op)", "rl_pp_op"),
    ("rl_pp_smo", "RL+PP · v4 (smo)", "rl_pp_smo"),
]
SLOW_TRAJ = [("sine_slow", "sine (slow)"), ("spiral_slow", "spiral (slow)"),
             ("star_round_slow", "round star (slow)"), ("star_slow", "star (slow)")]
CKEY_META = {  # ckey -> (logged controller name, a time stamp that resolves the version)
    "lab8": ("lab8", None), "lab8_tuned": ("lab8_tuned", None), "pp": ("pp", None), "pp_tuned": ("pp_tuned", None),
    "rl_lab8_v1": ("rl_lab8", datetime(2026, 12, 8)), "rl_lab8_dec9": ("rl_lab8", datetime(2026, 12, 9, 13)),
    "rl_lab8_v2": ("rl_lab8_v2", None), "rl_lab8_op": ("rl_lab8_op", None), "rl_lab8_smo": ("rl_lab8_smo", None),
    "rl_pp_v1": ("rl_pp", datetime(2026, 12, 8)), "rl_pp_dec9": ("rl_pp", datetime(2026, 12, 9, 13)),
    "rl_pp_op": ("rl_pp_op", None), "rl_pp_smo": ("rl_pp_smo", None), "rl_pure": ("rl", None),
}


def cmeta(ckey: str) -> dict:
    c, when = CKEY_META[ckey]
    return S.controller_meta(c, when)


def slow_grid(r: pd.DataFrame, env: str, name: str, sims: dict, title_note: str, xlim=(0.13, 80),
              trajs=SLOW_TRAJ, sim_label="real-like simulation (classical_vs_rl.md)", flag=None):
    sub = r[(r.env == env) & (r.speed == "slow")]
    rows = [row for row in SLOW_ROWS if (sub.ckey == row[0]).any()]
    fig, axs = S.new_fig(1664, 720, 1, len(trajs), sharey=True)
    ny = len(rows)
    for k, (traj, ttl) in enumerate(trajs):
        ax = axs[k]
        S.clean_axes(ax, "x")
        log_x(ax, *xlim, ticks=(0.2, 0.5, 1, 2, 5, 10, 20, 50, 100))
        ax.set_ylim(ny - 0.4, -0.6)
        ax.set_title(ttl, fontsize=S.pt(S.FS["label"]))
        fam_prev = None
        for i, (ckey, lab, simrow) in enumerate(rows):
            m = cmeta(ckey)
            fam = m["family"] if m["family"] in ("lab8", "pp") else m["family"]
            grp = "L" if fam in ("lab8", "rl_lab8") else "P"
            if fam_prev is not None and grp != fam_prev:
                ax.axhline(i - 0.5, color=S.AXIS, lw=S.pt(1.5), zorder=1)
            fam_prev = grp
            if simrow is not None and traj in sims.columns:
                v = sims.loc[simrow, traj]
                ax.plot([v, v], [i - 0.32, i + 0.32], color=S.TEXT2, lw=S.pt(2.5), zorder=2,
                        solid_capstyle="butt")
            cell = sub[(sub.ckey == ckey) & (sub.trajectory == traj)].sort_values("datetime")
            n = len(cell)
            offs = np.linspace(-0.18, 0.18, n) if n > 1 else [0.0]
            ux, uy = [], []
            for (_, run), dy in zip(cell.iterrows(), offs):
                S.mark(ax, run.rms_cm, i + dy, m, size_px=17)
                if not run.reached_goal:
                    fail_mark(ax, run.rms_cm, i + dy, size_px=19)
                if flag and run.run_id in flag:
                    ax.annotate(flag[run.run_id], (run.rms_cm, i + dy), xytext=(14, 0), textcoords="offset points",
                                fontsize=S.pt(S.FS["small"]), color=S.TEXT2, va="center", ha="left")
                if run.run_id in FLOOR_UNCERTAIN:
                    ux.append(run.rms_cm)
                    uy.append(i + dy)
            flag_uncertain(ax, ux, uy)
        ax.set_yticks(range(ny))
        ax.set_yticklabels([row[1] for row in rows])
        ax.tick_params(axis="y", length=0)
        if k > 0:
            ax.tick_params(axis="y", labelleft=False)
    fig.supxlabel("RMS error of the tracked point, cm (log scale)", fontsize=S.pt(S.FS["label"]),
                  color=S.TEXT2, x=0.995, ha="right")
    h = [Line2D([], [], marker="o", ls="", color=S.TEXT2, markersize=S.pt(14), label="one run (colour = family, marker = version)"),
         Line2D([], [], marker="x", ls="", color=S.TEXT, markeredgewidth=S.pt(2.6), markersize=S.pt(15),
                label="did not reach the goal"),
         Line2D([], [], marker="|", ls="", color=S.TEXT2, markeredgewidth=S.pt(2.5), markersize=S.pt(22),
                label=sim_label)]
    fig.legend(handles=h, loc="outside upper center", ncol=3, fontsize=S.pt(S.FS["small"]),
               handletextpad=0.4, columnspacing=2.0, borderaxespad=0.2)
    fig.text(0.004, 0.012, title_note, fontsize=S.pt(S.FS["small"]), color=S.TEXT2, ha="left", va="bottom")
    fig.get_layout_engine().set(wspace=0.04)
    return S.save(fig, name)


def fig_slow_flat(r, sims):
    return slow_grid(r, "real_flat", "real_slow_flat", sims["slow_reallike"],
                     "flat floor · Dec 8–9 · error from wheel odometry")


def fig_slow_uneven(r, sims):
    flag = {rid: "*" for rid in UNEVEN_BY_IMU}
    p = slow_grid(r, "real_uneven", "real_slow_uneven", sims["slow_reallike"],
                  "uneven terrain · Dec 9 · error from wheel odometry · * floor inferred from IMU pitch",
                  trajs=[t for t in SLOW_TRAJ if t[0] != "star_round_slow"],
                  sim_label="real-like simulation, flat floor", flag=flag, xlim=(0.13, 120))
    return p


# ============================================================== figure 2: sim-to-real gap ladder
LADDER_ROWS = [("lab8", "lab8", "Lab 8"), ("pp", "pp", "Pure pursuit"), ("rl_lab8_v1", "rl_lab8", "RL + Lab 8 (v1)"),
               ("rl_pp_v1", "rl_pp", "RL + PP (v1)"), ("rl_pure", "rl", "Pure RL")]


def fig_gap_ladder(r, sims):
    real = r[(r.robot == "real") & (r.floor == "flat") & (r.speed == "nominal")]
    shapes = ["eight", "sine", "spiral"]
    fig, axs = S.new_fig(1664, 720, 1, 3, sharey=True)
    ny = len(LADDER_ROWS)
    table = []
    for k, shp in enumerate(shapes):
        ax = axs[k]
        S.clean_axes(ax, "x")
        log_x(ax, 0.006, 60, ticks=(0.01, 0.1, 1, 10))
        ax.set_ylim(ny - 0.08, -0.5)
        ax.set_title(shp, fontsize=S.pt(S.FS["label"]))
        for i, (ckey, fam, lab) in enumerate(LADDER_ROWS):
            m = cmeta(ckey)
            col = m["color"]
            mj, gz = sims["mujoco"][fam][shp], sims["gazebo"][fam][shp]
            runs = real[(real.ckey == ckey) & (real["shape"] == shp)]
            vals = runs.rms_cm.values
            med = float(np.median(vals)) if len(vals) else np.nan
            xs = [mj, gz] + ([med] if len(vals) else [])
            ax.plot(xs, [i] * len(xs), color=col, lw=S.pt(3), alpha=0.55, zorder=1, solid_capstyle="butt")
            ax.scatter([mj], [i], s=S.pt(17) ** 2, marker="o", facecolor=S.PAPER, edgecolor=col,
                       linewidths=S.pt(2.6), zorder=3)
            ax.scatter([gz], [i], s=S.pt(17) ** 2, marker="s", facecolor=S.PAPER, edgecolor=col,
                       linewidths=S.pt(2.6), zorder=3)
            if len(vals):
                n = len(vals)
                offs = np.linspace(-0.2, 0.2, n) if n > 1 else [0.0]
                for (_, run), dy in zip(runs.sort_values("rms_cm").iterrows(), offs):
                    ax.scatter([run.rms_cm], [i + dy], s=S.pt(15) ** 2, marker="o", facecolor=col,
                               edgecolor=S.PAPER, linewidths=S.pt(1.5), zorder=4)
                    if not run.reached_goal:
                        fail_mark(ax, run.rms_cm, i + dy)
                txt = f"real {med:.1f} cm" if n == 1 else f"real {vals.min():.1f}–{vals.max():.1f} cm, n = {n}"
                ax.annotate(txt, (vals.max(), i + 0.30), xytext=(10, 0), textcoords="offset points",
                            fontsize=S.pt(S.FS["small"]), color=S.TEXT2, va="top", ha="right")
            else:
                ax.annotate("no real run", (gz, i), xytext=(14, 0), textcoords="offset points",
                            fontsize=S.pt(S.FS["small"]), color=S.TEXT2, va="center", ha="left",
                            style="italic")
            table.append(dict(shape=shp, controller=lab, mujoco_cm=mj, gazebo_cm=gz, real_n=len(vals),
                              real_median_cm=med, real_min_cm=vals.min() if len(vals) else np.nan,
                              real_max_cm=vals.max() if len(vals) else np.nan,
                              real_runs=";".join(runs.run_id)))
        ax.set_yticks(range(ny))
        ax.set_yticklabels([row[2] for row in LADDER_ROWS])
        ax.tick_params(axis="y", length=0)
        if k > 0:
            ax.tick_params(axis="y", labelleft=False)
    fig.supxlabel("RMS error of the tracked point, cm (log scale)", fontsize=S.pt(S.FS["label"]),
                  color=S.TEXT2, x=0.995, ha="right")
    h = [Line2D([], [], marker="o", ls="", markerfacecolor=S.PAPER, markeredgecolor=S.TEXT2,
                markeredgewidth=S.pt(2.6), markersize=S.pt(15), label="MuJoCo (training simulator)"),
         Line2D([], [], marker="s", ls="", markerfacecolor=S.PAPER, markeredgecolor=S.TEXT2,
                markeredgewidth=S.pt(2.6), markersize=S.pt(15), label="Gazebo + ROS 2 node"),
         Line2D([], [], marker="o", ls="", color=S.TEXT2, markersize=S.pt(14), label="real robot, each run")]
    fig.legend(handles=h, loc="outside upper center", ncol=3, fontsize=S.pt(S.FS["small"]),
               handletextpad=0.4, columnspacing=2.4, borderaxespad=0.2)
    fig.text(0.004, 0.012, "nominal-speed paths · residual RL = the Nov 24 (v1) policies · real: wheel odometry",
             fontsize=S.pt(S.FS["small"]), color=S.TEXT2, ha="left", va="bottom")
    pd.DataFrame(table).to_csv(S.DATA / "real_gap_ladder.csv", index=False, float_format="%.3f")
    return S.save(fig, "real_gap_ladder"), pd.DataFrame(table)


# ============================================================== figure 3: why pure RL failed
def run_df(folder, run_id):
    return S.load_run(S.RUNS / folder / f"{run_id}.csv")


def meas_rates(df):
    """Odometry-derived forward speed and turn rate (smoothed over 5 steps = 0.25 s)."""
    t = df.t.values
    dt = np.diff(t)
    dt[dt < 1e-6] = np.nan
    th = df.theta.values
    v = (np.diff(df.x.values) * np.cos(th[:-1]) + np.diff(df.y.values) * np.sin(th[:-1])) / dt
    w = np.diff(np.unwrap(th)) / dt
    k = np.ones(5) / 5
    v = np.convolve(np.nan_to_num(v), k, "same")
    w = np.convolve(np.nan_to_num(w), k, "same")
    return t[1:], v, w


def fig_pure_rl(r):
    T = S.load_traj("eight")
    pure = r[(r.ckey == "rl_pure") & (r.robot == "real") & (r["shape"] == "eight")].sort_values("rms_cm")
    best, worst = pure.iloc[0], pure.iloc[-1]
    lab = r[r.run_id == "figure8_004_lab8_20261119-181835"].iloc[0]
    gzr = r[(r.run_id == "eight_rl") & (r.folder == "gazebo")].iloc[0]
    fig = plt.figure(figsize=(16.64, 7.2), layout="constrained")
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.6])
    ax = fig.add_subplot(gs[:, 0])
    ax.plot(T["x"], T["y"], color=S.REF, lw=S.pt(10), alpha=0.45, solid_capstyle="round", zorder=1,
            label="reference")
    mrl, mlab = cmeta("rl_pure"), cmeta("lab8")
    for row, col, ls, lbl in [
            (lab, mlab["color"], "-", f"Lab 8 · {lab.rms_cm:.1f} cm"),
            (best, mrl["color"], (0, (1.2, 1.3)), f"pure RL best · {best.rms_cm:.1f} cm"),
            (worst, mrl["color"], "-", f"pure RL worst · {worst.rms_cm:.1f} cm")]:
        df = run_df(row.folder, row.run_id)
        f = to_file_frame(df, T)
        X, Y = f(df.px, df.py)
        a = (df.t <= row.ref_s).values
        ax.plot(X[a], Y[a], color=col, lw=S.pt(3), ls=ls, zorder=3, label=lbl)
    ax.set_aspect("equal")
    ax.set_xlim(-0.68, 0.68)
    ax.set_ylim(-0.68, 0.68)
    ax.set_xticks([-0.5, 0, 0.5])
    ax.set_yticks([-0.5, 0, 0.5])
    ax.set_xlabel("x, m")
    ax.set_ylabel("y, m")
    ax.legend(loc="lower left", fontsize=S.pt(S.FS["small"]), handlelength=1.1, handletextpad=0.5,
              borderaxespad=0.05, borderpad=0.2, labelspacing=0.25, frameon=True, facecolor=S.PAPER,
              edgecolor="none", framealpha=0.9)
    ax.set_title(f"eight, real robot · pure RL best and worst of {len(pure)} runs", fontsize=S.pt(S.FS["small"]),
                 fontweight="normal", color=S.TEXT2)
    dfw = run_df(worst.folder, worst.run_id)
    dfl = run_df(lab.folder, lab.run_id)
    dfg = run_df("gazebo", "eight_rl")
    dgl = run_df("gazebo", "eight_lab8")
    axv = fig.add_subplot(gs[0, 1])
    axw = fig.add_subplot(gs[1, 1], sharex=axv)
    axg = fig.add_subplot(gs[2, 1], sharex=axv)
    ttl = dict(fontsize=S.pt(S.FS["small"]), fontweight="normal", color=S.TEXT2, pad=S.pt(6))
    for a_ in (axv, axw, axg):
        S.clean_axes(a_, "y")
    axv.plot(dfl.t, dfl.v_cmd, color=mlab["color"], lw=S.pt(2.5))
    axv.plot(dfw.t, dfw.v_cmd, color=mrl["color"], lw=S.pt(2.5))
    axv.axhline(S.V_MAX, color=S.TEXT2, lw=S.pt(1.5), ls=(0, (4, 3)))
    axv.set_ylim(0, 0.25)
    axv.set_yticks([0, 0.1, 0.2])
    axv.set_ylabel("m/s")
    axv.set_title(f"real robot, speed command · at the 0.22 m/s limit: pure RL worst run "
                  f"{worst.v_cmd_at_limit_pct:.0f}%, Lab 8 {lab.v_cmd_at_limit_pct:.0f}%", **ttl)
    t_, vm, wm = meas_rates(dfw)
    axw.plot(dfw.t, dfw.w_cmd, color=mrl["color"], lw=S.pt(2.5), label="pure RL command")
    axw.plot(t_, wm, color=S.TEXT, lw=S.pt(1.8), alpha=0.8, label="measured (odometry)")
    for sgn in (-1, 1):
        axw.axhline(sgn * S.W_MAX, color=S.TEXT2, lw=S.pt(1.5), ls=(0, (4, 3)))
    axw.set_ylim(-2.4, 2.4)
    axw.set_yticks([-2, 0, 2])
    axw.set_ylabel("rad/s")
    axw.legend(loc="lower right", ncol=1, fontsize=S.pt(S.FS["small"]), handlelength=1.4, borderaxespad=0.15,
               labelspacing=0.2, frameon=True, facecolor=S.PAPER, edgecolor="none", framealpha=0.9)
    axw.set_title(f"real robot, turn rate · measured / commanded: pure RL worst run {worst.turn_ratio:.2f}, "
                  f"Lab 8 {lab.turn_ratio:.2f}", **ttl)
    axg.plot(dgl.t, dgl.w_cmd, color=mlab["color"], lw=S.pt(2.2))
    axg.plot(dfg.t, dfg.w_cmd, color=mrl["color"], lw=S.pt(2.0))
    for sgn in (-1, 1):
        axg.axhline(sgn * S.W_MAX, color=S.TEXT2, lw=S.pt(1.5), ls=(0, (4, 3)))
    axg.set_ylim(-2.4, 2.4)
    axg.set_yticks([-2, 0, 2])
    axg.set_ylabel("rad/s")
    gzl = r[(r.run_id == "eight_lab8") & (r.folder == "gazebo")].iloc[0]
    axg.set_title(f"Gazebo, turn command · at the ±2 rad/s limit: pure RL {gzr.w_cmd_at_limit_pct:.0f}%, "
                  f"Lab 8 {gzl.w_cmd_at_limit_pct:.0f}% of steps", **ttl)
    axg.set_xlabel("time, s")
    axv.set_xlim(0, T["duration"] + 0.5)
    plt.setp(axv.get_xticklabels(), visible=False)
    plt.setp(axw.get_xticklabels(), visible=False)
    return S.save(fig, "real_pure_rl"), dict(best=best, worst=worst, lab=lab, gz=gzr, pure=pure)


# ============================================================== figure 4: star_slow overlays
STAR_RUNS = [  # (ckey, chosen run) on star_slow, flat floor (slower_real)
    ("lab8", None), ("rl_lab8_op", None), ("pp", None), ("rl_pp_smo", None)]


def star_runs(r):
    sub = r[(r.env == "real_flat") & (r.trajectory == "star_slow")]
    out = []
    for ckey, _ in STAR_RUNS:
        c = sub[sub.ckey == ckey].sort_values("rms_cm")
        out.append((ckey, c.iloc[0], len(c)))          # best run of that controller
    return out


STAR_SHORT = {"lab8": "Lab 8", "rl_lab8_op": "RL + Lab 8 v3 (op)", "pp": "Pure pursuit",
              "rl_pp_smo": "RL + PP v4 (smo)"}


def fig_overlay_star(r):
    T = S.load_traj("star_slow")
    runs = star_runs(r)
    paths = {}
    for ckey, row, n in runs:
        df = run_df(row.folder, row.run_id)
        f = to_file_frame(df, T)
        a = (df.t <= row.ref_s).values
        X, Y = f(df.px.values[a], df.py.values[a])
        paths[ckey] = (X, Y, row, n, df[a])
    i_tip = int(np.argmin(np.abs(T["t"] - 36.7)))           # the star tip at (1.30, -0.17)
    cx, cy = T["x"][i_tip], T["y"][i_tip]
    zx, zy = (cx - 0.255, cx + 0.035), (cy - 0.25, cy + 0.085)
    fig = plt.figure(figsize=(10.88, 7.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 0.87])
    pairs = [("lab8", "rl_lab8_op"), ("pp", "rl_pp_smo")]
    handles = {}
    for k, (c1, c2) in enumerate(pairs):
        ax = fig.add_subplot(gs[k, 0])
        az = fig.add_subplot(gs[k, 1])
        for a_ in (ax, az):
            a_.plot(T["x"], T["y"], color=S.REF, lw=S.pt(9), alpha=0.45, solid_capstyle="round", zorder=1)
        for ck in (c1, c2):
            X, Y, row, n, _ = paths[ck]
            col = cmeta(ck)["color"]
            ax.plot(X, Y, color=col, lw=S.pt(2.2), zorder=3)
            az.plot(X, Y, color=col, lw=S.pt(3), zorder=3)
            extra = f" · best of {n}" if n > 1 else ""
            handles[ck] = Line2D([], [], color=col, lw=S.pt(3), label=f"{STAR_SHORT[ck]}\n{row.rms_cm:.2f} cm{extra}")
        ax.set_aspect("equal")
        ax.set_xlim(-0.14, 1.38)
        ax.set_ylim(-0.97, 0.06)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_yticks([-0.5, 0])
        ax.tick_params(labelsize=S.pt(S.FS["small"]))
        if k == 1:
            ax.set_xlabel("x, m", fontsize=S.pt(S.FS["small"]))
        else:
            ax.tick_params(labelbottom=False)
        ax.set_ylabel("y, m", fontsize=S.pt(S.FS["small"]))
        ax.add_patch(plt.Rectangle((zx[0], zy[0]), zx[1] - zx[0], zy[1] - zy[0], fill=False, ec=S.TEXT2,
                                   lw=S.pt(1.8), ls=(0, (3, 2)), zorder=5))
        ax.legend(handles=[handles[c1], handles[c2]], loc="center left", bbox_to_anchor=(1.01, 0.5),
                  fontsize=S.pt(S.FS["small"]), handlelength=1.1, handletextpad=0.5, labelspacing=0.9,
                  borderaxespad=0.0, frameon=False)
        az.set_aspect("equal")
        az.set_xlim(*zx)
        az.set_ylim(*zy)
        az.set_xticks([])
        az.set_yticks([])
        for sp in ("left", "bottom"):
            az.spines[sp].set_visible(False)
        az.grid(False)
        az.add_patch(plt.Rectangle((zx[0], zy[0]), zx[1] - zx[0], zy[1] - zy[0], fill=False, ec=S.TEXT2,
                                   lw=S.pt(1.8), ls=(0, (3, 2)), zorder=5, clip_on=False))
        az.plot([zx[1] - 0.075, zx[1] - 0.025], [zy[0] + 0.02] * 2, color=S.TEXT2, lw=S.pt(3),
                solid_capstyle="butt")
        az.text(zx[1] - 0.05, zy[0] + 0.028, "5 cm", ha="center", va="bottom", fontsize=S.pt(S.FS["small"]),
                color=S.TEXT2)
        if k == 0:
            az.set_title("zoom on one star tip", fontsize=S.pt(S.FS["small"]), fontweight="normal",
                         color=S.TEXT2)
            ax.set_title("star (slow), real robot, flat floor", fontsize=S.pt(S.FS["small"]),
                         fontweight="normal", color=S.TEXT2)
    note(fig, 0.995, 0.01, "cm = RMS error of the offset point (odometry)", ha="right", va="bottom")
    return S.save(fig, "real_overlay_star"), paths, (cx, cy)


def corner_bands(T, thr=0.5):
    """Time intervals where the reference turns faster than thr rad/s (the star tips: it pivots almost in place)."""
    m = np.abs(T["thdot"]) > thr
    out, st = [], None
    for i, on in enumerate(m):
        if on and st is None:
            st = i
        if not on and st is not None:
            out.append((T["t"][st], T["t"][i - 1]))
            st = None
    if st is not None:
        out.append((T["t"][st], T["t"][-1]))
    return out


def frozen_pose_episodes(df, t_end, min_rows=3):
    """Stretches where the logged pose (x, y, theta) repeats for >= min_rows control steps (odometry not updated)."""
    d = df[df.t <= t_end].reset_index(drop=True)
    same = np.r_[False, (np.diff(d.x) == 0) & (np.diff(d.y) == 0) & (np.diff(d.theta) == 0)]
    eps, i = [], 0
    while i < len(d):
        if same[i]:
            j = i
            while j < len(d) and same[j]:
                j += 1
            if j - i >= min_rows:
                eps.append(dict(t0=float(d.t[i - 1]), dur_s=float(d.t[j - 1] - d.t[i - 1]),
                                err0_cm=float(d.err_cm[i - 1]), err1_cm=float(d.err_cm[j - 1])))
            i = j
        else:
            i += 1
    return eps


def fig_err_time_star(r):
    T = S.load_traj("star_slow")
    runs = {ck: (row, n) for ck, row, n in star_runs(r)}
    bands = corner_bands(T)
    fig, axes = S.new_fig(1664, 600, nrows=2, sharex=True)
    pairs = [("lab8", "rl_lab8_op"), ("pp", "rl_pp_smo")]
    peaks = {}
    for ax, (c1, c2) in zip(axes, pairs):
        for a, b in bands:
            ax.axvspan(a, b, color=S.REF, alpha=0.22, lw=0, zorder=0)
        h = []
        for ck in (c1, c2):
            row, n = runs[ck]
            df = run_df(row.folder, row.run_id)
            d = df[df.t <= row.ref_s]
            col = cmeta(ck)["color"]
            ax.plot(d.t, d.err_cm, color=col, lw=S.pt(2.6), zorder=3)
            extra = f" · best of {n}" if n > 1 else ""
            h.append(Line2D([], [], color=col, lw=S.pt(3), label=f"{STAR_SHORT[ck]}\n{row.rms_cm:.2f} cm RMS{extra}"))
            tip = d[(d.t >= 35.4) & (d.t <= 38.0)]
            fr = frozen_pose_episodes(df, row.ref_s)
            peaks[ck] = dict(run_id=row.run_id, rms_cm=row.rms_cm, max_cm=float(d.err_cm.max()),
                             t_max=float(d.t.iloc[int(np.argmax(d.err_cm.values))]),
                             tip_max_cm=float(tip.err_cm.max()), n=n, frozen_episodes=len(fr),
                             frozen_max_s=max([e["dur_s"] for e in fr], default=0.0))
        ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=S.pt(S.FS["small"]),
                  handlelength=1.1, handletextpad=0.5, labelspacing=0.7, borderaxespad=0.0, frameon=False)
        ax.set_ylim(0, 9.5)
        ax.set_yticks([0, 4, 8])
        S.clean_axes(ax, "y")
        ax.tick_params(labelsize=S.pt(S.FS["tick"]))
        ax.set_ylabel("error, cm", fontsize=S.pt(S.FS["label"]))
    axes[0].set_xlim(0, T["duration"])
    axes[1].set_xlabel("time, s", fontsize=S.pt(S.FS["label"]))
    axes[0].set_title("star (slow), real robot, flat floor · grey bands: the reference pivots at a corner",
                      fontsize=S.pt(S.FS["small"]), color=S.TEXT2, loc="left", fontweight="normal")
    a, b = [bd for bd in bands if bd[0] <= 36.7 <= bd[1]][0]
    axes[0].text((a + b) / 2, 9.3, "tip in the zoom", ha="center", va="top", fontsize=S.pt(S.FS["small"]),
                 color=S.TEXT2)
    note(fig, 0.995, 0.993, "narrow spikes: the logged odometry pose froze for 0.15–0.4 s", ha="right",
         va="top")
    pd.DataFrame([dict(ckey=k, **v) for k, v in peaks.items()]).to_csv(S.DATA / "real_star_runs.csv",
                                                                         index=False, float_format="%.3f")
    return S.save(fig, "real_err_time_star"), peaks, bands


# ============================================================== figure 5: tuned gains, sim vs real
TUNED_ROWS = [("lab8", "Lab 8"), ("lab8_tuned", "Lab 8 · tuned gains"), ("pp", "Pure pursuit"),
              ("pp_tuned", "PP · tuned gains")]
PATH_DY = {"sine_slow": -0.15, "spiral_slow": -0.05, "star_round_slow": 0.05, "star_slow": 0.15}


def fig_tuned(r, sims):
    mj, rl = sims["slow_mujoco"], sims["slow_reallike"]
    fig, axs = S.new_fig(1088, 720, 1, 2, sharey=True)
    ny = len(TUNED_ROWS)
    table = []
    for ax, env, ttl in zip(axs, ("real_flat", "real_uneven"), ("flat floor · Dec 8–9", "uneven terrain · Dec 9")):
        sub = r[(r.env == env) & (r.speed == "slow")]
        S.clean_axes(ax, "x")
        log_x(ax, 0.02, 90, ticks=(0.02, 0.1, 0.5, 2, 10, 50))
        ax.set_ylim(ny - 0.66, -0.52)
        ax.set_title(ttl, fontsize=S.pt(S.FS["label"]))
        for i, (ckey, lab) in enumerate(TUNED_ROWS):
            m = cmeta(ckey)
            ax.scatter([mj.loc[ckey, "mean"]], [i], s=S.pt(15) ** 2, marker="o", facecolor=S.PAPER,
                       edgecolor=S.TEXT2, linewidths=S.pt(2.2), zorder=2)
            v = rl.loc[ckey, "mean"]
            ax.plot([v, v], [i - 0.22, i + 0.22], color=S.TEXT2, lw=S.pt(2.5), zorder=2, solid_capstyle="butt")
            cell = sub[sub.ckey == ckey].sort_values("datetime")
            flags = []  # (x, y, symbol) of runs whose floor is inferred (*) or uncertain (?)
            for _, run in cell.iterrows():
                dy = PATH_DY[run.trajectory]
                S.mark(ax, run.rms_cm, i + dy, m, size_px=16)
                if not run.reached_goal:
                    fail_mark(ax, run.rms_cm, i + dy, size_px=18)
                if run.run_id in UNEVEN_BY_IMU or run.run_id in FLOOR_UNCERTAIN:
                    flags.append((run.rms_cm, i + dy, "*" if run.run_id in UNEVEN_BY_IMU else "?"))
            # one label per cluster of overlapping flagged runs (same row offset, within 25% in x)
            flags.sort()
            groups = []
            for x, y, sym in flags:
                if groups and groups[-1][1] == y and groups[-1][2] == sym and x / groups[-1][0][-1] < 1.25:
                    groups[-1][0].append(x)
                else:
                    groups.append(([x], y, sym))
            for xs, y, sym in groups:
                ax.annotate(sym * len(xs), (math.sqrt(xs[0] * xs[-1]), y), xytext=(0, 9),
                            textcoords="offset points", fontsize=S.pt(S.FS["small"]), color=S.TEXT2,
                            va="bottom", ha="center")
            table.append(dict(env=env, ckey=ckey, n=len(cell), goal=int(cell.reached_goal.sum()),
                              median_cm=float(cell.rms_cm.median()) if len(cell) else np.nan,
                              min_cm=float(cell.rms_cm.min()) if len(cell) else np.nan,
                              max_cm=float(cell.rms_cm.max()) if len(cell) else np.nan,
                              median_jitter=float(cell.jitter.median()) if len(cell) else np.nan,
                              mujoco_mean_cm=float(mj.loc[ckey, "mean"]), reallike_mean_cm=float(v)))
            ax.text(0.022, i - 0.36, f"reached goal: {int(cell.reached_goal.sum())} of {len(cell)}",
                    ha="left", va="center", fontsize=S.pt(S.FS["small"]), color=S.TEXT2)
        ax.set_yticks(range(ny))
        ax.set_yticklabels([lab for _, lab in TUNED_ROWS])
        ax.tick_params(axis="y", length=0)
    axs[1].tick_params(axis="y", labelleft=False)
    fig.supxlabel("RMS error, cm (log scale)", fontsize=S.pt(S.FS["label"]),
                  color=S.TEXT2, x=0.995, ha="right")
    h = [Line2D([], [], marker="o", ls="", color=S.TEXT2, markersize=S.pt(13), label="real run (4 slow paths)"),
         Line2D([], [], marker="x", ls="", color=S.TEXT, markeredgewidth=S.pt(2.6), markersize=S.pt(14),
                label="did not reach the goal"),
         Line2D([], [], marker="o", ls="", markerfacecolor=S.PAPER, markeredgecolor=S.TEXT2,
                markeredgewidth=S.pt(2.2), markersize=S.pt(13), label="MuJoCo, mean of the 4 paths"),
         Line2D([], [], marker="|", ls="", color=S.TEXT2, markeredgewidth=S.pt(2.5), markersize=S.pt(20),
                label="real-like simulation, mean")]
    fig.legend(handles=h, loc="outside upper center", ncol=2, fontsize=S.pt(S.FS["small"]),
               handletextpad=0.4, columnspacing=1.6, borderaxespad=0.2)
    fig.text(0.004, 0.012, "real: wheel odometry · ? floor uncertain · * floor from IMU pitch",
             fontsize=S.pt(S.FS["small"]), color=S.TEXT2, ha="left", va="bottom")
    fig.get_layout_engine().set(wspace=0.04)
    pd.DataFrame(table).to_csv(S.DATA / "real_tuned.csv", index=False, float_format="%.3f")
    return S.save(fig, "real_tuned"), pd.DataFrame(table)


def dominant_period(t, w):
    """Period (s) of the strongest oscillation in a turn-command trace (FFT peak above 0.2 Hz)."""
    tt = np.arange(t[0], t[-1], 0.05)
    ww = np.interp(tt, t, w)
    ww = ww - ww.mean()
    f = np.fft.rfftfreq(len(ww), 0.05)
    p = np.abs(np.fft.rfft(ww))
    k = f > 0.2
    return float(1.0 / f[k][np.argmax(p[k])])


def fig_tuned_trace(r):
    runs = [("lab8", "spiral_slow_lab8_20261208-151329", "default gains (k = 1)"),
            ("lab8_tuned", "spiral_slow_lab8_tuned_20261208-135315", "tuned gains (k ≈ 8.5)")]
    fig, axs = S.new_fig(800, 720, 2, 1, sharex=True, sharey=True)
    info = {}
    win = (5.0, 20.0)
    for ax, (ckey, rid, lab) in zip(axs, runs):
        row = r[r.run_id == rid].iloc[0]
        df = run_df(row.folder, rid)
        d = df[df.t <= row.ref_s]
        t, v, w = meas_rates(d)
        col = cmeta(ckey)["color"]
        ax.axhline(2, color=S.TEXT2, lw=S.pt(1.6), ls=(0, (4, 3)), zorder=1)
        ax.axhline(-2, color=S.TEXT2, lw=S.pt(1.6), ls=(0, (4, 3)), zorder=1)
        ax.plot(d.t, d.w_cmd, color=col, lw=S.pt(2.6), zorder=3, label="command")
        ax.plot(t, w, color=S.TEXT, lw=S.pt(1.8), zorder=4, label="measured (odometry)")
        S.clean_axes(ax, "y")
        ax.set_ylim(-2.45, 2.45)
        ax.set_yticks([-2, 0, 2])
        ax.tick_params(labelsize=S.pt(S.FS["tick"]))
        ax.set_ylabel("turn rate, rad/s", fontsize=S.pt(S.FS["label"]))
        ax.set_title(f"{lab} · {row.rms_cm:.2f} cm RMS · jitter {row.jitter:.3f} rad/s per step", loc="left",
                     fontsize=S.pt(S.FS["small"]), color=S.TEXT2, fontweight="normal")
        a = (d.t >= 2.0).values
        info[ckey] = dict(run_id=rid, rms_cm=float(row.rms_cm), jitter=float(row.jitter),
                          w_cmd_at_limit_pct=float(row.w_cmd_at_limit_pct), turn_ratio=float(row.turn_ratio),
                          period_s=dominant_period(d.t.values[a], d.w_cmd.values[a]),
                          w_cmd_std=float(d.w_cmd[a].std()))
    axs[0].legend(loc="center", bbox_to_anchor=(0.5, 0.2), fontsize=S.pt(S.FS["small"]), frameon=False,
                  ncol=2, handlelength=1.2, columnspacing=1.2)
    axs[1].set_xlim(*win)
    axs[1].set_xlabel("time, s (spiral, slow; real robot, flat floor)", fontsize=S.pt(S.FS["label"]))
    return S.save(fig, "real_tuned_trace"), info


# ============================================================== figure 6: repeatability
SHORT = {"lab8": "Lab 8", "lab8_tuned": "Lab 8 tuned", "pp": "PP", "pp_tuned": "PP tuned", "rl_pure": "pure RL",
         "rl_lab8_v1": "RL+Lab 8 v1", "rl_lab8_v2": "RL+Lab 8 v2", "rl_lab8_dec9": "RL+Lab 8 Dec 9",
         "rl_lab8_op": "RL+Lab 8 v3", "rl_lab8_smo": "RL+Lab 8 v4", "rl_pp_v1": "RL+PP v1",
         "rl_pp_dec9": "RL+PP Dec 9", "rl_pp_op": "RL+PP v3", "rl_pp_smo": "RL+PP v4"}


def path_label(path: str) -> str:
    """'star_full' -> 'full star', 'star_round_slow' -> 'round star slow' (also accepts logged names)."""
    base = {"figure8_004": "eight", "random_004": "star_full"}.get(path, path)
    slow = base.endswith("_slow")
    base = base.replace("_slow", "")
    base = {"star_round": "round star", "star_full": "full star"}.get(base, base)
    return base + (" slow" if slow else "")


def repeat_groups(r):
    """Controller x physical path x floor groups with 2+ real runs. Grouped by the physical path, not the
    logged name: `star` was the full-size star on Dec 6 and the half-size one from Dec 7, and the Nov 19
    names figure8_004 / random_004 are eight / star_full (same reference to 1e-5 m)."""
    real = r[r.robot == "real"]
    rows = []
    for (floor, path, ckey), g in real.groupby(["floor", "path", "ckey"]):
        if len(g) < 2:
            continue
        rows.append(dict(floor=floor, path=path, trajectories=";".join(sorted(set(g.trajectory))), ckey=ckey,
                         n=len(g), min_cm=g.rms_cm.min(), median_cm=g.rms_cm.median(), max_cm=g.rms_cm.max(),
                         ratio=g.rms_cm.max() / g.rms_cm.min(), goal=int(g.reached_goal.sum()),
                         sessions=g.session_date.nunique(), runs=";".join(g.sort_values("datetime").run_id)))
    return pd.DataFrame(rows).sort_values(["ratio", "max_cm"]).reset_index(drop=True)


def fig_repeatability(r):
    G = repeat_groups(r)
    G.to_csv(S.DATA / "real_repeatability.csv", index=False, float_format="%.3f")
    half = (len(G) + 1) // 2
    fig, axs = S.new_fig(1664, 720, 1, 2)
    for ax, part in zip(axs, (G.iloc[:half], G.iloc[half:])):
        S.clean_axes(ax, "x")
        log_x(ax, 0.5, 200, ticks=(1, 2, 5, 10, 20, 50, 100))
        ny = half
        ax.set_ylim(ny - 0.4, -0.6)
        labels = []
        for i, (_, g) in enumerate(part.iterrows()):
            m = cmeta(g.ckey)
            runs = r[r.run_id.isin(g.runs.split(";"))]
            ax.plot([g.min_cm, g.max_cm], [i, i], color=S.AXIS, lw=S.pt(2.4), zorder=1, solid_capstyle="round")
            for _, run in runs.iterrows():
                S.mark(ax, run.rms_cm, i, m, size_px=15)
                if not run.reached_goal:
                    fail_mark(ax, run.rms_cm, i, size_px=17)
            ax.text(g.max_cm * 1.4, i, f"{g.ratio:.1f}×", va="center", ha="left", fontsize=S.pt(S.FS["small"]),
                    color=S.TEXT2)
            env = " · uneven" if g.floor == "uneven" else ""
            unsure = sum(rid in FLOOR_UNCERTAIN for rid in g.runs.split(";"))
            flag = f" ({unsure} ?)" if unsure else ""
            days = "†" if g.sessions > 1 else ""
            labels.append(f"{SHORT[g.ckey]} · {path_label(g.path)}{env} · n = {g.n}{days}{flag}")
        ax.set_yticks(range(len(part)))
        ax.set_yticklabels(labels, fontsize=S.pt(S.FS["small"]))
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=S.pt(S.FS["small"]))
    fig.supxlabel("RMS error per run, cm (log) · label = worst ÷ best", fontsize=S.pt(S.FS["label"]),
                  color=S.TEXT2, x=0.995, ha="right")
    fig.text(0.004, 0.012, "× no goal · † runs on 2 days · ? floor uncertain · wheel odometry",
             fontsize=S.pt(S.FS["small"]), color=S.TEXT2, ha="left", va="bottom")
    return S.save(fig, "real_repeatability"), G


# ============================================================== figure 7: every real run, in order
ITER_SLOTS = [  # (session, speed or None, tick label)
    ("Nov 19", None, "Nov 19\nLab 8"), ("Nov 23", None, "Nov 23\npure RL"), ("Nov 24", None, "Nov 24\nPP, RL v1"),
    ("Dec 6", None, "Dec 6\nRL v2–v4"), ("Dec 7", None, "Dec 7\nmore paths"), ("Dec 8", "nominal", "Dec 8\neight"),
    ("Dec 8", "slow", "Dec 8\nslow, tuned"), ("Dec 9 flat", None, "Dec 9\nRL Dec 9"),
    ("Dec 9 uneven", None, "Dec 9\nuneven")]
FAM_DX = {"lab8": -0.28, "pp": -0.14, "rl_lab8": 0.0, "rl_pp": 0.14, "rl": 0.28}


def fig_iterations(r):
    real = r[r.robot == "real"].copy()
    real["session"] = real.apply(session_of, axis=1)
    fig, ax = S.new_fig(1664, 720)
    S.clean_axes(ax, "y")
    log_y(ax, 0.4, 150, ticks=(0.5, 1, 2, 5, 10, 20, 50, 100))
    table, ticks = [], []
    for k, (sess, speed, lab) in enumerate(ITER_SLOTS):
        g = real[(real.session == sess) & ((real.speed == speed) if speed else True)]
        for fam, gf in g.groupby("family"):
            gf = gf.sort_values("datetime")
            n = len(gf)
            dxs = np.linspace(-0.05, 0.05, n) if n > 1 else [0.0]
            for (_, run), dx in zip(gf.iterrows(), dxs):
                x = k + FAM_DX[fam] + dx
                S.mark(ax, x, run.rms_cm, cmeta(run.ckey), size_px=13)
                if not run.reached_goal:
                    fail_mark(ax, x, run.rms_cm, size_px=14)
        med = float(g.rms_cm.median())
        ax.plot([k - 0.4, k + 0.4], [med, med], color=S.TEXT, lw=S.pt(2.4), zorder=4, solid_capstyle="butt")
        ticks.append(f"{lab}\ngoal {int(g.reached_goal.sum())}/{len(g)}")
        table.append(dict(session=sess, speed=speed or ",".join(sorted(g.speed.unique())), n=len(g),
                          goal=int(g.reached_goal.sum()), median_cm=med, min_cm=float(g.rms_cm.min()),
                          max_cm=float(g.rms_cm.max())))
    ax.axvline(5.5, color=S.TEXT2, lw=S.pt(1.8), ls=(0, (4, 3)), zorder=1)
    ax.text(5.58, 120, "slow paths from here: no wheel above 0.17 m/s", ha="left", va="center",
            fontsize=S.pt(S.FS["small"]), color=S.TEXT2)
    ax.set_xlim(-0.55, len(ITER_SLOTS) - 0.45)
    ax.set_xticks(range(len(ITER_SLOTS)))
    ax.set_xticklabels(ticks, fontsize=S.pt(S.FS["small"]))
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("RMS error, cm (log scale)", fontsize=S.pt(S.FS["label"]))
    fams = [("lab8", "Lab 8"), ("pp", "Pure pursuit"), ("rl_lab8", "RL + Lab 8"), ("rl_pp", "RL + PP"),
            ("rl", "Pure RL")]
    h = [Line2D([], [], marker="o", ls="", color=S.FAMILIES[f]["color"], markersize=S.pt(13), label=l) for f, l in fams]
    h += [Line2D([], [], color=S.TEXT, lw=S.pt(2.4), label="median of the session"),
          Line2D([], [], marker="x", ls="", color=S.TEXT, markeredgewidth=S.pt(2.6), markersize=S.pt(14),
                 label="did not reach the goal")]
    fig.legend(handles=h, loc="outside upper center", ncol=7, fontsize=S.pt(S.FS["small"]), handletextpad=0.3,
               columnspacing=1.2, borderaxespad=0.2)
    pd.DataFrame(table).to_csv(S.DATA / "real_iterations.csv", index=False, float_format="%.3f")
    return S.save(fig, "real_iterations"), pd.DataFrame(table)


# ============================================================== figure 8: turn-command jitter vs error
GZ_ROWS = [("Lab 8", "lab8", "Lab 8"), ("old RL + Lab 8", "rl_lab8_v1", "v1"), ("v3 RL + Lab 8", "rl_lab8_op", "v3"),
           ("v4 RL + Lab 8 (late data)", "rl_lab8_smo", "v4"), ("pure pursuit", "pp", "PP"),
           ("old RLPP", "rl_pp_v1", "v1"), ("v3 RLPP", "rl_pp_op", "v3"), ("v4 RLPP (late data)", "rl_pp_smo", "v4")]
JIT_VARIANTS = {"lab8": [("lab8", "Lab 8"), ("lab8_tuned", "tuned gains"), ("rl_lab8_v1", "+RL v1"),
                         ("rl_lab8_dec9", "+RL Dec 9"), ("rl_lab8_op", "+RL v3"), ("rl_lab8_smo", "+RL v4")],
                "pp": [("pp", "PP"), ("pp_tuned", "tuned gains"), ("rl_pp_v1", "+RL v1"), ("rl_pp_dec9", "+RL Dec 9"),
                       ("rl_pp_op", "+RL v3"), ("rl_pp_smo", "+RL v4")]}


def fig_jitter(r, sims):
    rms, jit = gazebo_v4_split(sims["gazebo_v4"])
    fig = plt.figure(figsize=(16.64, 7.2), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.12, 1.12])
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])
    ax2 = fig.add_subplot(gs[2], sharex=ax1, sharey=ax1)
    xt = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
    # Gazebo: one point per controller, average of the 4 test paths
    log_x(ax0, 0.007, 0.6, ticks=(0.01, 0.02, 0.05, 0.1, 0.2, 0.5))
    log_y(ax0, 0.15, 1.3, ticks=(0.2, 0.5, 1))
    S.clean_axes(ax0, "both")
    gz = []
    place = {  # label, (dx, dy) in points, ha
        "Lab 8": ("Lab 8", (12, -14), "left"), "old RL + Lab 8": ("RL+Lab 8 v1", (-6, -20), "right"),
        "v3 RL + Lab 8": ("RL+Lab 8 v3", (12, 0), "left"), "v4 RL + Lab 8 (late data)": ("RL+Lab 8 v4", (12, 0), "left"),
        "pure pursuit": ("PP", (12, 0), "left"), "old RLPP": ("RL+PP v1", (0, 18), "center"),
        "v3 RLPP": ("RL+PP v3", (-12, 0), "right"), "v4 RLPP (late data)": ("RL+PP v4", (12, 0), "left")}
    for row, ckey, lab in GZ_ROWS:
        x, y = float(jit.loc[row, "average"]), float(rms.loc[row, "average"])
        S.mark(ax0, x, y, cmeta(ckey), size_px=19)
        gz.append(dict(row=row, ckey=ckey, jitter=x, rms_cm=y))
        txt, (dx, dy), ha = place[row]
        ax0.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                     fontsize=S.pt(S.FS["small"]), color=S.TEXT2)
    ax0.set_title("Gazebo · mean of 4 paths", fontsize=S.pt(S.FS["label"]))
    ax0.set_ylabel("RMS error, cm (log scale)", fontsize=S.pt(S.FS["label"]))
    # real robot, slow paths (Dec 8-9, flat and uneven)
    sub = r[(r.robot == "real") & (r.speed == "slow")]
    real_rows = []
    for ax, fam, ttl in ((ax1, "lab8", "real robot · Lab 8 family"), (ax2, "pp", "real robot · pure pursuit family")):
        S.clean_axes(ax, "both")
        h = []
        for ckey, lab in JIT_VARIANTS[fam]:
            g = sub[sub.ckey == ckey]
            if not len(g):
                continue
            m = cmeta(ckey)
            for _, run in g.iterrows():
                S.mark(ax, run.jitter, run.rms_cm, m, size_px=15)
                if not run.reached_goal:
                    fail_mark(ax, run.jitter, run.rms_cm, size_px=16)
            face = m["color"] if m.get("filled", True) else S.PAPER
            h.append(Line2D([], [], marker=m["marker"], ls="", markerfacecolor=face, markeredgecolor=m["color"],
                            markeredgewidth=S.pt(2.2), markersize=S.pt(14), label=f"{lab} ({len(g)})"))
            real_rows.append(dict(family=fam, ckey=ckey, n=len(g), median_jitter=float(g.jitter.median()),
                                  median_rms_cm=float(g.rms_cm.median()), goal=int(g.reached_goal.sum())))
        ax.legend(handles=h, loc="upper left", ncol=2, fontsize=S.pt(S.FS["small"]), handletextpad=0.2,
                  columnspacing=0.8, borderaxespad=0.3, labelspacing=0.3, frameon=True, facecolor=S.PAPER,
                  edgecolor="none", framealpha=0.9)
        ax.set_title(ttl, fontsize=S.pt(S.FS["label"]))
        g = sub[sub.ckey.isin([c for c, _ in JIT_VARIANTS[fam]])]
        c = float(np.corrcoef(np.log(g.jitter), np.log(g.rms_cm))[0, 1])
        real_rows.append(dict(family=fam, ckey="all", n=len(g), corr_log=c))
    log_x(ax1, 0.007, 0.6, ticks=(0.01, 0.02, 0.05, 0.1, 0.2, 0.5))
    log_y(ax1, 0.4, 300, ticks=(0.5, 1, 2, 5, 10, 20, 50, 100))
    ax2.tick_params(axis="y", labelleft=False)
    ax1.set_ylabel("RMS error, cm (log scale)", fontsize=S.pt(S.FS["label"]))
    fig.supxlabel("turn-command jitter: mean |change of w| per 50 ms step, rad/s (log scale)",
                  fontsize=S.pt(S.FS["label"]), color=S.TEXT2, x=0.995, ha="right")
    fig.text(0.004, 0.012, "real: slow paths, Dec 8–9, flat + uneven · × did not reach the goal",
             fontsize=S.pt(S.FS["small"]), color=S.TEXT2, ha="left", va="bottom")
    pd.DataFrame(gz).to_csv(S.DATA / "real_jitter_gazebo.csv", index=False, float_format="%.3f")
    pd.DataFrame(real_rows).to_csv(S.DATA / "real_jitter.csv", index=False, float_format="%.3f")
    return S.save(fig, "real_jitter"), pd.DataFrame(gz), pd.DataFrame(real_rows)


# ============================================================== figure 9: the robot turns less than commanded
FAM_ORDER = [("lab8", "Lab 8"), ("pp", "Pure pursuit"), ("rl_lab8", "RL + Lab 8"), ("rl_pp", "RL + PP"), ("rl", "Pure RL")]


def fig_turn_follow(r):
    real = r[(r.robot == "real") & r.turn_ratio.notna()]
    fig, (a1, a2) = S.new_fig(1088, 720, 1, 2)
    for _, run in real.sort_values("datetime").iterrows():
        meta = dict(color=S.FAMILIES[run.family]["color"], marker="o", filled=True)
        S.mark(a1, run.v_cmd_at_limit_pct, run.turn_ratio, meta, size_px=12)
        S.mark(a2, run.turn_ratio, run.rms_cm, meta, size_px=12)
        if not run.reached_goal:
            fail_mark(a2, run.turn_ratio, run.rms_cm, size_px=13)
    S.clean_axes(a1, "both")
    S.clean_axes(a2, "both")
    a1.set_xlim(-3, 100)
    a1.set_ylim(0, 1.05)
    a1.set_xlabel("steps commanding the 0.22 m/s limit, %", fontsize=S.pt(S.FS["label"]))
    a1.set_ylabel("turn ratio: odometry / command", fontsize=S.pt(S.FS["label"]))
    a2.set_xlim(0, 1.05)
    log_y(a2, 0.4, 150, ticks=(0.5, 1, 2, 5, 10, 20, 50, 100))
    a2.set_xlabel("turn ratio: odometry / command", fontsize=S.pt(S.FS["label"]))
    a2.set_ylabel("RMS error, cm (log scale)", fontsize=S.pt(S.FS["label"]))
    for a in (a1, a2):
        a.tick_params(labelsize=S.pt(S.FS["tick"]))
    c1 = float(np.corrcoef(real.v_cmd_at_limit_pct, real.turn_ratio)[0, 1])
    c2 = float(np.corrcoef(real.turn_ratio, np.log(real.rms_cm))[0, 1])
    a1.set_title(f"r = {c1:.2f} · {len(real)} real runs".replace("-", "−"), loc="left",
                 fontsize=S.pt(S.FS["small"]), color=S.TEXT2, fontweight="normal")
    a2.set_title(f"r = {c2:.2f} with the log of the error".replace("-", "−"), loc="left",
                 fontsize=S.pt(S.FS["small"]), color=S.TEXT2, fontweight="normal")
    h = [Line2D([], [], marker="o", ls="", color=S.FAMILIES[f]["color"], markersize=S.pt(12), label=l)
         for f, l in FAM_ORDER]
    h.append(Line2D([], [], marker="x", ls="", color=S.TEXT, markeredgewidth=S.pt(2.6), markersize=S.pt(13),
                    label="no goal"))
    fig.legend(handles=h, loc="outside upper center", ncol=6, fontsize=S.pt(S.FS["small"]), handletextpad=0.2,
               columnspacing=0.9, borderaxespad=0.2)
    hi = real[real.turn_ratio >= 0.6]
    lo = real[real.turn_ratio < 0.6]
    info = dict(n=len(real), r_vlimit_ratio=c1, r_ratio_logrms=c2, n_hi=len(hi), n_lo=len(lo),
                med_rms_hi=float(hi.rms_cm.median()), med_rms_lo=float(lo.rms_cm.median()),
                goal_hi=int(hi.reached_goal.sum()), goal_lo=int(lo.reached_goal.sum()),
                med_vlim_hi=float(hi.v_cmd_at_limit_pct.median()), med_vlim_lo=float(lo.v_cmd_at_limit_pct.median()),
                median_ratio=float(real.turn_ratio.median()))
    pd.DataFrame([info]).to_csv(S.DATA / "real_turn_follow.csv", index=False, float_format="%.3f")
    return S.save(fig, "real_turn_follow"), info


# ============================================================== figure 10: slow-path scorecard
SCORE_ROWS = ["lab8", "lab8_tuned", "rl_lab8_dec9", "rl_lab8_op", "rl_lab8_smo",
              "pp", "pp_tuned", "rl_pp_dec9", "rl_pp_op", "rl_pp_smo"]
SCORE_LABEL = {"lab8": "Lab 8", "lab8_tuned": "Lab 8 · tuned gains", "rl_lab8_dec9": "RL+Lab 8 · Dec 9",
               "rl_lab8_op": "RL+Lab 8 · v3 (op)", "rl_lab8_smo": "RL+Lab 8 · v4 (smo)", "pp": "Pure pursuit",
               "pp_tuned": "PP · tuned gains", "rl_pp_dec9": "RL+PP · Dec 9", "rl_pp_op": "RL+PP · v3 (op)",
               "rl_pp_smo": "RL+PP · v4 (smo)"}


def fig_scorecard(r):
    sub = r[(r.robot == "real") & (r.speed == "slow")]
    stats = []
    for ck in SCORE_ROWS:
        g = sub[sub.ckey == ck]
        stats.append(dict(ckey=ck, label=SCORE_LABEL[ck], n=len(g), n_flat=int((g.env == "real_flat").sum()),
                          n_uneven=int((g.env == "real_uneven").sum()), median_cm=float(g.rms_cm.median()),
                          q1_cm=float(g.rms_cm.quantile(0.25)), q3_cm=float(g.rms_cm.quantile(0.75)),
                          goal=int(g.reached_goal.sum()), goal_pct=100 * float(g.reached_goal.mean()),
                          median_sat_pct=float(g.saturated_pct.median()), median_jitter=float(g.jitter.median())))
    st = pd.DataFrame(stats).sort_values("median_cm").reset_index(drop=True)
    st.to_csv(S.DATA / "real_scorecard.csv", index=False, float_format="%.3f")
    fig = plt.figure(figsize=(16.64, 7.2), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[2.1, 1.0, 1.0])
    a1 = fig.add_subplot(gs[0])
    a2 = fig.add_subplot(gs[1], sharey=a1)
    a3 = fig.add_subplot(gs[2], sharey=a1)
    ny = len(st)
    for i, row in st.iterrows():
        m = cmeta(row.ckey)
        g = sub[sub.ckey == row.ckey]
        offs = np.linspace(-0.22, 0.22, len(g)) if len(g) > 1 else [0.0]
        for (_, run), dy in zip(g.sort_values("datetime").iterrows(), offs):
            S.mark(a1, run.rms_cm, i + dy, m, size_px=13)
            if not run.reached_goal:
                fail_mark(a1, run.rms_cm, i + dy, size_px=14)
        a1.plot([row.median_cm] * 2, [i - 0.36, i + 0.36], color=S.TEXT, lw=S.pt(3), zorder=4,
                solid_capstyle="butt")
        a2.barh(i, row.goal_pct, height=0.55, color=m["color"], alpha=0.85, zorder=2)
        a2.text(103, i, f"{row.goal}/{row.n}", va="center", ha="left", fontsize=S.pt(S.FS["small"]),
                color=S.TEXT2)
        a3.barh(i, row.median_sat_pct, height=0.55, color=m["color"], alpha=0.85, zorder=2)
        a3.text(row.median_sat_pct + 2, i, f"{row.median_sat_pct:.0f}%", va="center", ha="left",
                fontsize=S.pt(S.FS["small"]), color=S.TEXT2)
    S.clean_axes(a1, "x")
    log_x(a1, 0.4, 120, ticks=(0.5, 1, 2, 5, 10, 20, 50, 100))
    a1.set_ylim(ny - 0.45, -0.55)
    a1.set_yticks(range(ny))
    a1.set_yticklabels([f"{l} · n = {n}" for l, n in zip(st.label, st.n)], fontsize=S.pt(S.FS["small"]))
    a1.tick_params(axis="y", length=0)
    a1.tick_params(axis="x", labelsize=S.pt(S.FS["small"]))
    a1.set_xlabel("RMS error, cm (log) · black tick = median · × no goal", fontsize=S.pt(S.FS["label"]))
    for a, lab, lim in ((a2, "reached goal, %", 135), (a3, "saturated steps, % (median)", 100)):
        S.clean_axes(a, "x")
        a.set_xlim(0, lim)
        a.set_xticks([0, 50, 100])
        a.tick_params(axis="y", labelleft=False, length=0)
        a.tick_params(axis="x", labelsize=S.pt(S.FS["small"]))
        a.set_xlabel(lab, fontsize=S.pt(S.FS["label"]))
    a1.set_title("real robot (wheel odometry) · slow paths, flat + uneven, Dec 8–9 · pooled: the mix of paths and "
                 "floors differs per controller", loc="left",
                 fontsize=S.pt(S.FS["small"]), color=S.TEXT2, fontweight="normal")
    return S.save(fig, "real_scorecard"), st


# ============================================================== rosbags: commands vs odometry
def read_bag(path: Path):
    """(/cmd_vel [t, v, w], /odom [t_receive, x, y, yaw, v, w]) of a rosbag2 folder; t = receive time, s."""
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore
    cmd, od = [], []
    with AnyReader([path], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as rd:
        for conn, t, raw in rd.messages():
            m = rd.deserialize(raw, conn.msgtype)
            if conn.topic == "/odom":
                p, q = m.pose.pose.position, m.pose.pose.orientation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                od.append((t * 1e-9, p.x, p.y, yaw, m.twist.twist.linear.x, m.twist.twist.angular.z))
            elif conn.topic == "/cmd_vel":
                cmd.append((t * 1e-9, m.linear.x, m.angular.z))
    return np.array(cmd, float).reshape(-1, 3), np.array(od, float).reshape(-1, 6)


def pose_speed(od, t, window):
    """Odometry speed from the pose: distance travelled from t to t + window, / window (m/s)."""
    x0, y0 = np.interp(t, od[:, 0], od[:, 1]), np.interp(t, od[:, 0], od[:, 2])
    x1, y1 = np.interp(t + window, od[:, 0], od[:, 1]), np.interp(t + window, od[:, 0], od[:, 2])
    return np.hypot(x1 - x0, y1 - y0) / window


def bag_stats(r):
    """One row per command burst in runs/real_* bags, matched to the run log that starts with it."""
    rows = []
    real = r[r.robot == "real"]
    for bag in sorted((ROOT / "runs").glob("real_*")):
        try:
            cmd, od = read_bag(bag)
        except Exception as e:  # rosbags missing or unreadable bag: skip, say so
            print(f"skipping {bag.name}: {e}")
            continue
        nz = (np.abs(cmd[:, 1]) > 1e-9) | (np.abs(cmd[:, 2]) > 1e-9) if len(cmd) else np.zeros(0, bool)
        if not nz.any():
            rows.append(dict(bag=bag.name, odom_msgs=len(od), cmd_msgs=len(cmd), note="no motion commands"))
            continue
        tn = cmd[nz, 0]
        cut = np.where(np.diff(tn) > 2)[0]
        for s, e in zip([tn[0], *tn[cut + 1]], [*tn[cut], tn[-1]]):
            row = dict(bag=bag.name, odom_msgs=len(od), cmd_msgs=len(cmd), burst_s=e - s)
            # the run log whose file time stamp is closest to the burst start (local time, PST)
            stamp = pd.Timestamp(s, unit="s", tz="UTC").tz_convert("America/Los_Angeles").tz_localize(None)
            row["start"] = stamp.strftime("%Y-%m-%d %H:%M:%S")
            d = (pd.to_datetime(real.datetime) - stamp).abs()
            k = d.idxmin()
            if d[k] <= pd.Timedelta(seconds=5):
                run = real.loc[k]
                df = run_df(run.folder, run.run_id)
                c = cmd[(cmd[:, 0] >= s - 1e-6)][: len(df)]
                n = min(len(c), len(df))
                row.update(run_id=run.run_id, max_abs_dv_cmd=float(np.abs(c[:n, 1] - df.v_cmd.values[:n]).max()),
                           max_abs_dw_cmd=float(np.abs(c[:n, 2] - df.w_cmd.values[:n]).max()))
            g = np.arange(s + 1.0, e, 0.01)
            idx = np.searchsorted(cmd[:, 0], g, side="right") - 1
            vc, wc = cmd[idx, 1], cmd[idx, 2]
            o = od[(od[:, 0] > s - 1) & (od[:, 0] < e + 2) & (np.abs(od[:, 5]) < 10)]
            lags = np.arange(0, 0.61, 0.01)
            for key, cc, col in (("v", vc, 4), ("w", wc, 5)):
                rr = [np.corrcoef(cc, np.interp(g + L, o[:, 0], o[:, col]))[0, 1] for L in lags]
                row[f"lag_{key}_s"] = float(lags[int(np.argmax(rr))])
                row[f"corr_{key}"] = float(np.max(rr))
            # speed actually achieved while the command sits at the 0.22 m/s limit: odometry distance
            # over 0.5 s windows vs the command averaged over the same window 0.2 s earlier
            tw = np.arange(s + 1.0, e - 1.0, 0.05)
            vp = pose_speed(od, tw, 0.5)
            cm = np.array([cmd[np.searchsorted(cmd[:, 0], np.arange(a - 0.2, a + 0.3, 0.01), side="right") - 1, 1].mean()
                           for a in tw])
            lim = cm > 0.215
            row["pct_windows_at_limit"] = 100 * float(lim.mean())
            row["median_v_at_limit"] = float(np.median(vp[lim])) if lim.any() else np.nan
            row["p95_v"] = float(np.percentile(vp, 95))
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(S.DATA / "real_bags.csv", index=False, float_format="%.4f")
    return out


def fig_bag_speed(r, bags):
    """Commanded vs odometry speed straight from the rosbags (two runs on the eight)."""
    picks = [("real_lab8_figure8", "figure8_004_lab8_20261119-181835", "lab8", "Lab 8 · Nov 19"),
             ("real_rl_eight_loop", "eight_rl_20261123-172949", "rl_pure", "pure RL · Nov 23")]
    fig, axs = S.new_fig(800, 720, 2, 1, sharex=True, sharey=True)
    info = {}
    for ax, (bag, rid, ckey, lab) in zip(axs, picks):
        cmd, od = read_bag(ROOT / "runs" / bag)
        row = bags[bags.run_id == rid].iloc[0]
        t0 = pd.Timestamp(row.start).tz_localize("America/Los_Angeles").tz_convert("UTC").timestamp()
        s = cmd[(cmd[:, 0] >= t0) & ((np.abs(cmd[:, 1]) > 1e-9) | (np.abs(cmd[:, 2]) > 1e-9)), 0][0]
        c = cmd[(cmd[:, 0] >= s) & (cmd[:, 0] <= s + row.burst_s)]
        col = cmeta(ckey)["color"]
        ax.axhline(0.22, color=S.TEXT2, lw=S.pt(1.6), ls=(0, (4, 3)), zorder=1)
        ax.step(c[:, 0] - s, c[:, 1], where="post", color=col, lw=S.pt(2.6), zorder=3, label="command (/cmd_vel)")
        tt = np.arange(s, s + row.burst_s - 0.5, 0.05)
        ax.plot(tt + 0.25 - s, pose_speed(od, tt, 0.5), color=S.TEXT, lw=S.pt(2.0), zorder=4,
                label="odometry (/odom, 0.5 s average)")
        S.clean_axes(ax, "y")
        ax.set_ylim(0, 0.27)
        ax.set_yticks([0, 0.1, 0.2])
        ax.tick_params(labelsize=S.pt(S.FS["tick"]))
        ax.set_ylabel("speed, m/s", fontsize=S.pt(S.FS["label"]))
        ax.set_title(f"{lab} · at the 0.22 m/s limit it drives {row.median_v_at_limit:.3f} m/s", loc="left",
                     fontsize=S.pt(S.FS["small"]), color=S.TEXT2, fontweight="normal")
        info[rid] = dict(bag=bag, median_v_at_limit=float(row.median_v_at_limit),
                         pct_windows_at_limit=float(row.pct_windows_at_limit), lag_v_s=float(row.lag_v_s),
                         lag_w_s=float(row.lag_w_s))
    axs[0].legend(loc="lower center", ncol=1, fontsize=S.pt(S.FS["small"]), frameon=False, handlelength=1.2,
                  borderaxespad=0.1)
    axs[1].set_xlim(0, 24.5)
    axs[1].set_xlabel("time, s (eight; rosbag of the real-robot run)", fontsize=S.pt(S.FS["label"]))
    return S.save(fig, "real_bag_speed"), info


# ============================================================== main
# ============================================================== figure 12: real vs the real-like simulator
def fig_transfer(r, sims):
    """Per run: real RMS / real-like-simulator RMS of the same controller on the same slow path (flat floor)."""
    from scipy.stats import spearmanr
    rl, mj = sims["slow_reallike"], sims["slow_mujoco"]
    sub = r[(r.env == "real_flat") & (r.speed == "slow")]
    runs, summ = [], []
    for ckey, lab, simrow in SLOW_ROWS:
        if simrow is None:
            continue
        g = sub[sub.ckey == ckey]
        for run in g.itertuples():
            pred = float(rl.loc[simrow, run.trajectory])
            runs.append(dict(ckey=ckey, label=lab, run_id=run.run_id, trajectory=run.trajectory, rms_cm=run.rms_cm,
                             reallike_cm=pred, ratio=run.rms_cm / pred, reached_goal=run.reached_goal))
        rr = np.array([x["ratio"] for x in runs if x["ckey"] == ckey])
        summ.append(dict(ckey=ckey, label=lab, n=len(g), goal=int(g.reached_goal.sum()),
                         real_median_cm=float(g.rms_cm.median()), reallike_mean_cm=float(rl.loc[simrow, "mean"]),
                         mujoco_mean_cm=float(mj.loc[simrow, "mean"]), median_ratio=float(np.median(rr)),
                         min_ratio=float(rr.min()), max_ratio=float(rr.max()),
                         median_jitter=float(g.jitter.median())))
    R, T = pd.DataFrame(runs), pd.DataFrame(summ).sort_values("median_ratio").reset_index(drop=True)
    rho_rl = float(spearmanr(T.real_median_cm, T.reallike_mean_cm)[0])
    rho_mj = float(spearmanr(T.real_median_cm, T.mujoco_mean_cm)[0])
    R.to_csv(S.DATA / "real_transfer_runs.csv", index=False, float_format="%.3f")
    T.assign(spearman_reallike=rho_rl, spearman_mujoco=rho_mj).to_csv(S.DATA / "real_transfer.csv", index=False,
                                                                      float_format="%.3f")

    fig, ax = S.new_fig(800, 720)
    S.clean_axes(ax, "x")
    log_x(ax, 0.6, 120, ticks=(1, 2, 5, 10, 20, 50, 100))
    ny = len(T)
    ax.set_ylim(ny - 0.45, -0.75)
    ax.axvline(1, color=S.REF, lw=S.pt(2.5), zorder=1)
    # the rows split cleanly by how much the turn command chatters on the robot (median per controller)
    k = int((T.median_jitter < 0.06).sum())
    assert (T.median_jitter[:k] < 0.06).all() and (T.median_jitter[k:] > 0.09).all()
    ax.axhline(k - 0.5, color=S.AXIS, lw=S.pt(1.5), zorder=1)
    ax.text(112, k - 0.58, f"turn-command jitter ≤ {T.median_jitter[:k].max():.3f}", ha="right", va="bottom",
            fontsize=S.pt(S.FS["small"]), color=S.TEXT2)
    ax.text(112, k - 0.42, f"≥ {T.median_jitter[k:].min():.3f} rad/s per step", ha="right", va="top",
            fontsize=S.pt(S.FS["small"]), color=S.TEXT2)
    for i, row in T.iterrows():
        m = cmeta(row.ckey)
        cell = R[R.ckey == row.ckey].sort_values("ratio")
        offs = np.linspace(-0.2, 0.2, len(cell)) if len(cell) > 1 else [0.0]
        ux, uy = [], []
        for run, dy in zip(cell.itertuples(), offs):
            S.mark(ax, run.ratio, i + dy, m, size_px=14)
            if not run.reached_goal:
                fail_mark(ax, run.ratio, i + dy, size_px=16)
            if run.run_id in FLOOR_UNCERTAIN:
                ux.append(run.ratio)
                uy.append(i + dy)
        flag_uncertain(ax, ux, uy, gap=0.25)
        ax.plot([row.median_ratio] * 2, [i - 0.34, i + 0.34], color=S.TEXT, lw=S.pt(3.2), zorder=4,
                solid_capstyle="butt")
    ax.set_yticks(range(ny))
    ax.set_yticklabels([f"{SHORT[k]}  {v:.1f}×" for k, v in zip(T.ckey, T.median_ratio)])
    ax.tick_params(axis="y", length=0, labelsize=S.pt(S.FS["small"]))
    ax.tick_params(axis="x", labelsize=S.pt(S.FS["tick"]))
    ax.set_xlabel("real RMS ÷ simulated RMS, same path (log)", fontsize=S.pt(S.FS["label"]), color=S.TEXT2)
    ax.set_title("real-like simulator · slow paths, flat floor", loc="left",
                 fontsize=S.pt(S.FS["small"]), color=S.TEXT2, fontweight="normal")
    h = [Line2D([], [], marker="o", ls="", color=S.TEXT2, markersize=S.pt(12), label="one run"),
         Line2D([], [], marker="x", ls="", color=S.TEXT, markeredgewidth=S.pt(2.6), markersize=S.pt(13),
                label="no goal"),
         Line2D([], [], marker="|", ls="", color=S.TEXT, markeredgewidth=S.pt(3.2), markersize=S.pt(20),
                label="median"),
         Line2D([], [], marker="|", ls="", color=S.REF, markeredgewidth=S.pt(2.5), markersize=S.pt(20),
                label="1× = as simulated")]
    fig.legend(handles=h, loc="outside upper center", ncol=4, fontsize=S.pt(S.FS["small"]), handletextpad=0.2,
               columnspacing=0.9, borderaxespad=0.2)
    return S.save(fig, "real_transfer"), T, R, rho_rl, rho_mj


def fmt(x, nd=2):
    return f"{x:.{nd}f}"


def main():
    plt.close("all")
    MANIFEST.clear()
    r = build_runs()
    r["session"] = r.apply(session_of, axis=1)
    r.to_csv(S.DATA / "real_runs.csv", index=False, float_format="%.4f")
    summary_table(r).to_csv(S.DATA / "real_summary.csv", index=False, float_format="%.3f")
    sims = sim_numbers()
    real = r[r.robot == "real"]
    flat_slow = real[(real.env == "real_flat") & (real.speed == "slow")]

    # 1 headline: slow paths, flat floor
    fig_slow_flat(r, sims)
    smo = flat_slow[flat_slow.ckey == "rl_lab8_smo"]
    op = flat_slow[flat_slow.ckey == "rl_lab8_op"]
    ppt = flat_slow[flat_slow.ckey == "pp_tuned"]
    pps = flat_slow[flat_slow.ckey == "rl_pp_smo"]
    lab = flat_slow[flat_slow.ckey == "lab8"]
    add_manifest(
        "real_slow_flat", "1664x720",
        "Every real-robot run on the four slow paths (sine, spiral, round star, star) on the flat floor, Dec 8-9: "
        "one dot per run (colour = controller family, marker = policy version or tuned gains), x = RMS error of the "
        "tracked point (log), with the real-like simulator's prediction as a grey tick; x = run did not reach the goal.",
        f"On the slow flat paths three residual RL policies have the lowest real medians (RL+Lab 8 v3 "
        f"{fmt(op.rms_cm.median())}, RL+PP v4 {fmt(pps.rms_cm.median())}, RL+Lab 8 v4 {fmt(smo.rms_cm.median())} cm vs "
        f"Lab 8 {fmt(lab.rms_cm.median())} cm); RL+Lab 8 v4 stayed within {fmt(smo.rms_cm.min())}-{fmt(smo.rms_cm.max())} "
        f"cm on all 4 paths, while tuned pure pursuit did not reach the goal in {int((~ppt.reached_goal).sum())} of "
        f"{len(ppt)} runs.",
        f"RL+Lab 8 v4 {fmt(smo.rms_cm.min())}-{fmt(smo.rms_cm.max())} cm (n={len(smo)}); RL+Lab 8 v3 "
        f"{fmt(op.rms_cm.min())}-{fmt(op.rms_cm.max())} cm (n={len(op)}); Lab 8 {fmt(lab.rms_cm.min())}-"
        f"{fmt(lab.rms_cm.max())} cm (n={len(lab)}); PP tuned {int(ppt.reached_goal.sum())}/{len(ppt)} reached the goal; "
        "real-like sim mean: Lab 8 0.95, RL+Lab 8 v4 0.64, PP 1.39 cm",
        "Error from wheel odometry (what the controller saw), not ground truth. 1-2 runs per cell (Lab 8 sine: 5); the 3 "
        "bracketed Lab 8 sine runs (Dec 8 15:35-15:37) may have been on uneven terrain (logged minutes before an uneven "
        f"session); Lab 8 flat median without them {fmt(lab[~lab.run_id.isin(FLOOR_UNCERTAIN)].rms_cm.median())} cm.",
        "Headline results slide: 'what works on the real robot'.")
    # 1b uneven terrain
    fig_slow_uneven(r, sims)
    une = real[real.env == "real_uneven"]
    add_manifest(
        "real_slow_uneven", "1664x720",
        "Same layout as real_slow_flat for the 40 real runs on the uneven terrain (Dec 9; sine, spiral, star slow).",
        f"On uneven terrain {int(une.reached_goal.sum())} of {len(une)} runs reached the goal; RL+Lab 8 v4, pure "
        "pursuit and Lab 8 stay at 1.2-4.3 cm, tuned gains have the worst medians, and the two largest errors are RL v3 "
        "runs (74.7 and 40.4 cm).",
        f"{len(une)} runs, {int(une.reached_goal.sum())} reached goal, median {fmt(une.rms_cm.median())} cm, "
        f"range {fmt(une.rms_cm.min())}-{fmt(une.rms_cm.max())} cm",
        "One Lab 8 star run (*) was logged in runs/real; its floor is inferred from IMU pitch. Sim ticks are flat-floor "
        "predictions.",
        "Uneven-terrain / robustness slide.")
    # 2 gap ladder
    _, ladder = fig_gap_ladder(r, sims)
    lad = ladder.dropna(subset=["real_median_cm"]).copy()
    lad["x"] = lad.real_median_cm / lad.mujoco_cm
    cls = lad[lad.controller.isin(["Lab 8", "Pure pursuit"])].x
    lrn = lad[~lad.controller.isin(["Lab 8", "Pure pursuit"])].x
    assert cls.max() < lrn.min()
    lv = ladder.set_index(["shape", "controller"]).real_median_cm
    add_manifest(
        "real_gap_ladder", "1664x720",
        "Sim-to-real gap per controller on the nominal-speed eight, sine and spiral: MuJoCo (open circle), Gazebo (open "
        "square) and real-robot runs (dots), log x.",
        "Relative to their simulation numbers, the learned controllers lose the most on the way to reality: residual "
        "RL v1 is 0.01-0.04 cm in MuJoCo, 0.2-0.6 cm in Gazebo and 2-27 cm on the real robot, pure RL 0.04 -> 1.8 -> "
        "5-18 cm, while the classical controllers degrade least (Lab 8 eight 0.22 -> 0.49 -> 1.6-2.9 cm). In absolute "
        f"real error the picture is mixed: on the sine RL+PP v1 ({lv['sine', 'RL + PP (v1)']:.1f} cm) beat pure pursuit "
        f"({lv['sine', 'Pure pursuit']:.1f} cm), on the spiral it did not ({lv['spiral', 'RL + PP (v1)']:.1f} vs "
        f"{lv['spiral', 'Pure pursuit']:.1f} cm); single runs.",
        "eight: Lab 8 0.22 / 0.49 / 1.55-2.90 cm (n=4); pure RL 0.04 / 1.81 / 5.45-17.58 cm (n=9); spiral: RL+PP v1 "
        f"0.02 / 0.23 / 27.36 cm; real median / MuJoCo: classical {cls.min():.0f}-{cls.max():.0f}x, learned "
        f"{lrn.min():.0f}x or more",
        "Nominal paths ask up to 0.25 m/s of a wheel; the real wheels top out near 0.19 m/s. Real runs are 1-9 per cell, "
        "MuJoCo/Gazebo are single deterministic numbers from results/*.md (rounded to 0.01 cm, so the learned ratios "
        "are rough).",
        "Sim-to-real gap slide (difficulties).")
    # 3 pure RL
    _, pr = fig_pure_rl(r)
    pu, l8 = pr["pure"], r[(r.robot == "real") & (r.ckey == "lab8") & (r.trajectory == "figure8_004")]
    add_manifest(
        "real_pure_rl", "1664x720",
        "Why pure RL failed on the real eight: x-y paths (Lab 8 vs pure RL best/worst of 9 runs), commanded speed at the "
        "0.22 m/s limit, commanded vs measured turn rate (real, worst pure-RL run), and the bang-bang turn command in Gazebo.",
        f"Pure RL commanded the 0.22 m/s speed limit on {pu.v_cmd_at_limit_pct.min():.0f}-"
        f"{pu.v_cmd_at_limit_pct.max():.0f}% of steps (Lab 8 {l8.v_cmd_at_limit_pct.min():.0f}-"
        f"{l8.v_cmd_at_limit_pct.max():.0f}%) and the robot achieved only {pu.turn_ratio.min():.2f}-"
        f"{pu.turn_ratio.max():.2f} of its commanded turn rate (Lab 8 {l8.turn_ratio.min():.2f}-{l8.turn_ratio.max():.2f}); "
        f"its error on the eight was {fmt(pu.rms_cm.min())}-{fmt(pu.rms_cm.max())} cm over {len(pu)} runs vs Lab 8 "
        f"{fmt(l8.rms_cm.min())}-{fmt(l8.rms_cm.max())} cm ({len(l8)} runs, Nov 19).",
        f"pure RL real eight n={len(pu)}, {fmt(pu.rms_cm.min())}-{fmt(pu.rms_cm.max())} cm, median "
        f"{fmt(pu.rms_cm.median())}; shown worst run: speed limit {pr['worst'].v_cmd_at_limit_pct:.0f}% vs Lab 8 "
        f"{pr['lab'].v_cmd_at_limit_pct:.0f}% of steps, turn ratio {pr['worst'].turn_ratio:.2f} vs "
        f"{pr['lab'].turn_ratio:.2f}; Gazebo eight at +-2 rad/s: pure RL {pr['gz'].w_cmd_at_limit_pct:.0f}%, Lab 8 "
        f"{r[(r.folder == 'gazebo') & (r.run_id == 'eight_lab8')].w_cmd_at_limit_pct.iloc[0]:.0f}% of steps",
        "Measured turn rate from odometry (5-step smoothing). Lab 8 run is from Nov 19 (runs/ros), pure RL from Nov 23. "
        "The traces show one run each (the worst pure-RL run, 17.58 cm).",
        "Pure-RL difficulties slide.")
    # 4 star overlays + error vs time
    fig_overlay_star(r)
    _, peaks, _ = fig_err_time_star(r)
    ss = flat_slow[flat_slow.trajectory == "star_slow"]
    star_other = {k: float(ss[ss.ckey == k].rms_cm.min()) for k in ("rl_lab8_smo", "rl_lab8_dec9", "rl_pp_op", "rl_pp_dec9")}
    assert all((ss.ckey == k).sum() == 1 for k in star_other)
    add_manifest(
        "real_overlay_star", "1088x720",
        "x-y paths of the best real run of Lab 8 vs RL+Lab 8 v3 (op) and pure pursuit vs RL+PP v4 (smo) on the slow star, "
        "flat floor, with a 5 cm-scale zoom on one tip.",
        f"On the slow star these two residual runs had about half the error of their base controller: Lab 8 "
        f"{fmt(peaks['lab8']['rms_cm'])} -> RL+Lab 8 v3 {fmt(peaks['rl_lab8_op']['rms_cm'])} cm, pure pursuit "
        f"{fmt(peaks['pp']['rms_cm'])} -> RL+PP v4 {fmt(peaks['rl_pp_smo']['rms_cm'])} cm (single runs; the Lab 8 run is "
        "the better of 2).",
        "; ".join(f"{STAR_SHORT[k]} {fmt(v['rms_cm'])} cm ({v['run_id']})" for k, v in peaks.items()) +
        f"; other residuals on the same path and floor: RL+Lab 8 v4 {fmt(star_other['rl_lab8_smo'])}, RL+Lab 8 Dec 9 "
        f"{fmt(star_other['rl_lab8_dec9'])}, RL+PP v3 {fmt(star_other['rl_pp_op'])}, RL+PP Dec 9 "
        f"{fmt(star_other['rl_pp_dec9'])} cm",
        "One run per controller (Lab 8: best of 2); not every residual beat its base on this path (RL+Lab 8 Dec 9 was "
        "worse than Lab 8); run-to-run spread is a median 2.6x (real_repeatability); odometry frame (drift not visible).",
        "Results slide next to real_err_time_star.")
    add_manifest(
        "real_err_time_star", "1664x600",
        "Tracking error vs time for the same four star runs; grey bands = the reference pivots at a corner.",
        "The classical controllers' errors peak within about 2 s after each corner pivot (Lab 8 0.8-2.05 s, pure "
        "pursuit 0.1-1.8 s), when the reference sets off along the next edge; the two residual runs have lower peaks "
        "(maximum error: pure pursuit 8.7 vs RL+PP v4 5.3 cm; Lab 8 5.6 vs RL+Lab 8 v3 1.7 cm).",
        "; ".join(f"{STAR_SHORT[k]} max {fmt(v['max_cm'])} cm at t={v['t_max']:.1f} s" for k, v in peaks.items()),
        "Narrow spikes are 0.15-0.4 s stretches where the logged odometry pose did not update while the reference moved; "
        "Lab 8's 5.63 cm maximum ends one of them (0.2 s, 3.8 -> 5.6 cm). One run per controller (Lab 8: best of 2).",
        "Results / where errors come from.")
    # 5 tuned gains
    _, tt = fig_tuned(r, sims)
    _, tinfo = fig_tuned_trace(r)
    slow_real = real[real.speed == "slow"]
    lt_j, l8_j = slow_real[slow_real.ckey == "lab8_tuned"].jitter, slow_real[slow_real.ckey == "lab8"].jitter
    assert lt_j.min() > l8_j.max()
    g = {(a, b): row for (a, b), row in tt.set_index(["env", "ckey"]).iterrows()}
    mjm, rlm = sims["slow_mujoco"]["mean"], sims["slow_reallike"]["mean"]
    assert rlm.pp_tuned >= rlm.pp  # "pure pursuit no better" in the real-like simulator
    add_manifest(
        "real_tuned", "1088x720",
        "Default vs Optuna-tuned gains for Lab 8 and pure pursuit on the 4 slow paths: MuJoCo and real-like simulation "
        "means vs every real run (flat and uneven), with goal counts.",
        f"Gains tuned in MuJoCo looked {min(mjm.pp / mjm.pp_tuned, mjm.lab8 / mjm.lab8_tuned):.1f}-"
        f"{max(mjm.pp / mjm.pp_tuned, mjm.lab8 / mjm.lab8_tuned):.1f}x better there (slow-path means), the real-like "
        f"simulator already showed less (Lab 8 {rlm.lab8 / rlm.lab8_tuned:.1f}x better, pure pursuit no better: "
        f"{rlm.pp:.2f} vs {rlm.pp_tuned:.2f} cm), and on the robot they transferred poorly: tuned pure pursuit "
        f"reached the goal in {int(g[('real_flat', 'pp_tuned')].goal)} of {int(g[('real_flat', 'pp_tuned')].n)} flat runs "
        f"(median {fmt(g[('real_flat', 'pp_tuned')].median_cm)} vs {fmt(g[('real_flat', 'pp')].median_cm)} cm); tuned Lab 8 "
        f"had a somewhat better flat median ({fmt(g[('real_flat', 'lab8_tuned')].median_cm)} vs "
        f"{fmt(g[('real_flat', 'lab8')].median_cm)} cm, n = {int(g[('real_flat', 'lab8_tuned')].n)} vs "
        f"{int(g[('real_flat', 'lab8')].n)}) but a worse uneven one ({fmt(g[('real_uneven', 'lab8_tuned')].median_cm)} vs "
        f"{fmt(g[('real_uneven', 'lab8')].median_cm)} cm) and its turn command chatters (real_tuned_trace).",
        f"MuJoCo mean Lab 8 {mjm.lab8:.2f} -> {mjm.lab8_tuned:.2f} cm, PP {mjm.pp:.2f} -> {mjm.pp_tuned:.2f} cm; "
        f"real-like Lab 8 {rlm.lab8:.2f} -> {rlm.lab8_tuned:.2f}, PP {rlm.pp:.2f} -> {rlm.pp_tuned:.2f}; real median "
        f"flat Lab 8 {fmt(g[('real_flat', 'lab8')].median_cm)} vs tuned {fmt(g[('real_flat', 'lab8_tuned')].median_cm)} cm; "
        f"uneven {fmt(g[('real_uneven', 'lab8')].median_cm)} vs {fmt(g[('real_uneven', 'lab8_tuned')].median_cm)} cm; "
        f"PP flat {fmt(g[('real_flat', 'pp')].median_cm)} vs tuned {fmt(g[('real_flat', 'pp_tuned')].median_cm)} cm",
        "Pooled over 4 paths (vertical position within a row = path). Tuning used MuJoCo + a 50 ms delay model, not the "
        "real-like simulator. Lab 8 flat includes 3 floor-uncertain sine runs (median without them "
        f"{fmt(lab[~lab.run_id.isin(FLOOR_UNCERTAIN)].rms_cm.median())} cm).",
        "Difficulties: tuning in simulation.")
    add_manifest(
        "real_tuned_trace", "800x720",
        "Turn-rate command and measured (odometry) turn rate for default vs tuned Lab 8 on the slow spiral, flat floor.",
        f"With the tuned gains (k about 8.5 vs 1) the real robot's turn command oscillates with a sustained "
        f"{tinfo['lab8_tuned']['period_s']:.1f} s period: turn-command jitter {tinfo['lab8_tuned']['jitter']:.3f} vs "
        f"{tinfo['lab8']['jitter']:.3f} rad/s per step.",
        f"default {fmt(tinfo['lab8']['rms_cm'])} cm, tuned {fmt(tinfo['lab8_tuned']['rms_cm'])} cm; w_cmd std "
        f"{tinfo['lab8']['w_cmd_std']:.2f} vs {tinfo['lab8_tuned']['w_cmd_std']:.2f} rad/s; dominant period "
        f"{tinfo['lab8_tuned']['period_s']:.2f} vs {tinfo['lab8']['period_s']:.2f} s; jitter on every slow-path run: "
        f"tuned {lt_j.min():.3f}-{lt_j.max():.3f} (n={len(lt_j)}), default {l8_j.min():.3f}-{l8_j.max():.3f} (n={len(l8_j)})",
        "One run each in the traces (representative: every tuned run chatters more than every default run); 15 s window "
        "of a 43 s run; measured turn rate from odometry.",
        "Difficulties: tuning in simulation (pairs with real_tuned).")
    # 6 repeatability
    _, G = fig_repeatability(r)
    add_manifest(
        "real_repeatability", "1664x720",
        f"All {len(G)} real-robot configurations (controller x path x floor) that were run 2+ times: every run as a dot, "
        "worst/best ratio as a label, sorted by that ratio.",
        f"Repeat runs of the same controller on the same path differ by a median factor {G.ratio.median():.1f}; "
        f"{int((G.ratio >= 2).sum())} of {len(G)} configurations differ by 2x or more, so single runs cannot rank "
        "controllers that are within 2x.",
        f"median worst/best {G.ratio.median():.2f}; {int((G.ratio >= 2).sum())}/{len(G)} >= 2x; most repeatable: "
        f"{SHORT[G.iloc[0].ckey]} {path_label(G.iloc[0].path)} {G.iloc[0].ratio:.2f}x; least: {SHORT[G.iloc[-1].ckey]} "
        f"{path_label(G.iloc[-1].path)} {G.iloc[-1].ratio:.1f}x; "
        f"within one day only ({int((G.sessions == 1).sum())} configurations): median "
        f"{G[G.sessions == 1].ratio.median():.2f}, {int((G[G.sessions == 1].ratio >= 2).sum())} >= 2x",
        f"n = {G.n.min()}-{G.n.max()} per configuration; grouped by physical path (the logged name 'star' was the "
        "full-size star on Dec 6 and the half-size one later); "
        f"{int((G.sessions > 1).sum())} configurations (†) pool runs from 2 days; 3 Lab 8 sine runs have an uncertain "
        "floor; error from wheel odometry.",
        "Rigor slide: run-to-run variability.")
    # 7 iterations
    _, it = fig_iterations(r)
    add_manifest(
        "real_iterations", "1664x720",
        f"All {len(real)} real-robot runs in time order by session (Nov 19 to Dec 9), coloured by controller family, "
        "with the session median and goal counts.",
        f"Session medians dropped from {fmt(it.median_cm[3], 1)} and {fmt(it.median_cm[4], 1)} cm (Dec 6-7, nominal "
        f"paths) to {fmt(it.median_cm[6], 1)} cm on the Dec 8 slow paths, which never ask a wheel for more than "
        "0.17 m/s (the real wheels top out near 0.19 m/s); the sessions also differ in paths and controllers, so this "
        "is a trend, not a controlled comparison.",
        "; ".join(f"{s} {sp}: n={n}, median {m:.2f} cm, goal {gl}/{n}" for s, sp, n, m, gl in
                  zip(it.session, it.speed, it.n, it.median_cm, it.goal)),
        "Sessions test different controller mixes and paths, so session medians are not a controlled comparison.",
        "Project timeline / iteration slide.")
    # 8 jitter
    _, gz, jr = fig_jitter(r, sims)
    Gj = gz.set_index("ckey").jitter
    Jj, Jr = (jr[jr.ckey != "all"].set_index("ckey")[c] for c in ("median_jitter", "median_rms_cm"))
    l8x = [Jj[k] / Jj.lab8 for k in ("lab8_tuned", "rl_lab8_v1", "rl_lab8_dec9", "rl_lab8_op")]
    ppx = [Jj[k] / Jj.pp for k in ("pp_tuned", "rl_pp_v1", "rl_pp_dec9", "rl_pp_op")]
    add_manifest(
        "real_jitter", "1664x720",
        "Turn-command jitter (mean |change of w| per step) vs RMS error: Gazebo means from results/gazebo_v4.md and "
        "every real slow-path run, Lab 8 family and pure pursuit family.",
        f"The late-data residual on Lab 8 (v4) is as smooth as Lab 8 itself (Gazebo jitter {Gj.rl_lab8_smo:.3f} vs "
        f"{Gj.lab8:.3f}, v1 {Gj.rl_lab8_v1:.3f}; real median {Jj.rl_lab8_smo:.3f} vs {Jj.lab8:.3f} rad/s per step) and "
        f"among the most accurate on the real robot (median {Jr.rl_lab8_smo:.2f} cm); on the robot, tuned Lab 8 and "
        f"the other RL+Lab 8 versions chatter {min(l8x):.1f}-{max(l8x):.1f}x more than Lab 8, and tuned pure pursuit "
        f"and RL+PP v1, v3 and Dec 9 {min(ppx):.1f}-{max(ppx):.1f}x more than pure pursuit.",
        f"Gazebo jitter Lab 8 {Gj.lab8:.3f}, RL+Lab 8 v1 {Gj.rl_lab8_v1:.3f}, v3 {Gj.rl_lab8_op:.3f}, v4 "
        f"{Gj.rl_lab8_smo:.3f}; real median jitter: " +
        ", ".join(f"{row.ckey} {row.median_jitter:.3f}" for row in jr[jr.ckey != "all"].itertuples()),
        "Gazebo jitter as published in results/gazebo_v4.md (per 50 ms step); the Dec 6 Gazebo logs behind it are not "
        "in the repo, and in the Nov 24 Gazebo logs that are, each command repeats for 2 rows (the simulated state "
        "updates every 0.1 s), which would halve per-step jitter, so compare Gazebo values with each other, not with "
        "the real ones. Real = per 50 ms control step from the run logs. Jitter alone does not predict "
        "error on the real robot (log-log r = " + ", ".join(f"{row.corr_log:.2f}" for row in jr[jr.ckey == 'all'].itertuples()) + ").",
        "Design / RL smoothing slide.")
    # 9 turn following
    _, tf = fig_turn_follow(r)
    add_manifest(
        "real_turn_follow", "1088x720",
        f"For all {tf['n']} real runs: how much of the commanded turn rate the robot achieved (odometry slope) vs the "
        "share of steps commanding the 0.22 m/s speed limit, and vs the RMS error.",
        f"Runs in which the robot turned as commanded were accurate (turn ratio >= 0.6: median {fmt(tf['med_rms_hi'])} cm, "
        f"{tf['goal_hi']} of {tf['n_hi']} reached the goal; below 0.6: median {fmt(tf['med_rms_lo'])} cm, {tf['goal_lo']} of "
        f"{tf['n_lo']}), and runs that commanded the 0.22 m/s limit more often turned less than commanded "
        f"(r = {tf['r_vlimit_ratio']:.2f}).",
        f"r(speed-limit share, turn ratio) = {tf['r_vlimit_ratio']:.2f}; r(turn ratio, log RMS) = {tf['r_ratio_logrms']:.2f}; "
        f"n = {tf['n']}",
        "Correlation, not proof of cause: a controller that falls behind also asks for top speed. Turn ratio = "
        "least-squares slope of the odometry turn rate on the commanded one (best lag 0-0.5 s).",
        "Difficulties: actuator limits (pairs with real_bag_speed).")
    # 10 scorecard
    _, st = fig_scorecard(r)
    add_manifest(
        "real_scorecard", "1664x720",
        f"Scorecard of the {len(st)} controllers run 7+ times on the slow paths (Dec 8-9, flat + uneven pooled; RL v1, "
        "1 run each, left out): every run's RMS error with the median, the share that reached the goal, and the median "
        "share of saturated steps.",
        f"{st.label[0]}, {st.label[1]} and {st.label[2]} have the lowest median errors "
        f"({fmt(st.median_cm[0])}-{fmt(st.median_cm[2])} cm, too close to rank among themselves) and rarely saturate "
        f"(median {st.median_sat_pct[:3].min():.0f}-{st.median_sat_pct[:3].max():.0f}% of steps); RL+PP v3 does not "
        f"share this (median {fmt(st.set_index('ckey').median_cm['rl_pp_op'])} cm, "
        f"{st.set_index('ckey').median_sat_pct['rl_pp_op']:.0f}% saturated); tuned pure pursuit is worst (median "
        f"{st.median_cm.iloc[-1]:.0f} cm, {st.goal.iloc[-1]}/{st.n.iloc[-1]} reached the goal, "
        f"{st.median_sat_pct.iloc[-1]:.0f}% of steps saturated).",
        "; ".join(f"{row.label} median {row.median_cm:.2f} cm, goal {row.goal}/{row.n}, sat {row.median_sat_pct:.0f}%"
                  for row in st.itertuples()),
        "Pooled over paths and floors; each controller ran a different mix (n_flat/n_uneven in real_scorecard.csv); "
        "n = 7-13 runs per controller; error from wheel odometry.",
        "Summary results slide.")
    # 11 rosbags
    bags = bag_stats(r)
    _, binfo = fig_bag_speed(r, bags)
    b = bags[bags.run_id.notna()]
    wl = {}
    for rid in b.run_id:
        row = r[r.run_id == rid].iloc[0]
        df = run_df(row.folder, rid)
        at = np.abs(df.v_cmd.values) >= 0.2199
        wl[rid] = float(np.median(np.abs(df.w_cmd.values[at])))
    lab_b, rl_b = b[b.bag == "real_lab8_figure8"], b[b.bag != "real_lab8_figure8"]
    wl_lab = float(np.median([v for k, v in wl.items() if "_lab8_" in k]))
    wl_rl = float(np.median([v for k, v in wl.items() if "_rl_" in k]))
    add_manifest(
        "real_bag_speed", "800x720",
        "Raw rosbag data from the real-robot runs: commanded speed (/cmd_vel) vs odometry speed (0.5 s average) on the "
        "eight for Lab 8 (Nov 19) and pure RL (Nov 23).",
        "Commanding the 0.22 m/s limit, the robot does about 0.19 m/s under Lab 8 and only about 0.16 m/s under pure "
        f"RL, which at that limit also commands about {wl_rl:.0f} rad/s of turn (median |w_cmd| per run: pure RL "
        f"{min(v for k, v in wl.items() if '_rl_' in k):.2f}-{max(v for k, v in wl.items() if '_rl_' in k):.2f}, Lab 8 "
        f"{min(v for k, v in wl.items() if '_lab8_' in k):.2f}-{max(v for k, v in wl.items() if '_lab8_' in k):.2f} "
        "rad/s); "
        f"the speed response lags the command by about {lab_b.lag_v_s.min():.2f}-{lab_b.lag_v_s.max():.2f} s under Lab 8 "
        f"(pure RL's speed fit is weak, r {rl_b.corr_v.min():.2f}-{rl_b.corr_v.max():.2f}) and the turn rate by at most "
        f"{b.lag_w_s.max():.2f} s.",
        f"{len(b)} command bursts in 4 bags match the run logs to log rounding (max |command difference| "
        f"{max(b.max_abs_dv_cmd.max(), b.max_abs_dw_cmd.max()):.1g}); speed at the limit: Lab 8 "
        f"{b[b.bag == 'real_lab8_figure8'].median_v_at_limit.min():.3f}-{b[b.bag == 'real_lab8_figure8'].median_v_at_limit.max():.3f} m/s, "
        f"pure RL {b[b.bag != 'real_lab8_figure8'].median_v_at_limit.min():.3f}-{b[b.bag != 'real_lab8_figure8'].median_v_at_limit.max():.3f} m/s; "
        f"best-fit lag speed {b.lag_v_s.min():.2f}-{b.lag_v_s.max():.2f} s, turn rate {b.lag_w_s.min():.2f}-{b.lag_w_s.max():.2f} s; "
        f"median |w_cmd| while v_cmd is at the limit: Lab 8 {min(v for k, v in wl.items() if '_lab8_' in k):.2f}-"
        f"{max(v for k, v in wl.items() if '_lab8_' in k):.2f}, pure RL {min(v for k, v in wl.items() if '_rl_' in k):.2f}-"
        f"{max(v for k, v in wl.items() if '_rl_' in k):.2f} rad/s",
        "Odometry, not ground truth; the raw /odom twist jumps between a low and a high value (mostly two low "
        "messages, then one high), so plotted speeds are computed from the pose over 0.5 s; lags are the best "
        "correlation of the command with that twist (0-0.6 s, 0.01 s steps), so they are rough. Lab 8 bag ranges "
        "include its 4 Nov 19 bursts (3 eights + 1 full star); a 5th bag (real_rl_figure8) has /odom only.",
        "Difficulties: actuator limits / why the slow paths.")
    # 12 real vs real-like simulation
    _, T, R, rho_rl, rho_mj = fig_transfer(r, sims)
    Tk = T.set_index("ckey")
    assert Tk.real_median_cm.idxmin() == "rl_lab8_op"
    k = int((T.median_jitter < 0.06).sum())
    smooth, chat = T[:k], T[k:]
    add_manifest(
        "real_transfer", "800x720",
        f"For every flat-floor slow-path run of the {len(T)} controllers that have a real-like simulation number "
        f"({len(R)} runs): real RMS error divided by the real-like simulator's RMS for the same controller and path; "
        "rows sorted by the median ratio (in the row label) and split by the controllers' median turn-command jitter "
        "on the robot.",
        f"Every controller's median run was worse on the robot than in the real-like simulator: by "
        f"{smooth.median_ratio.min():.1f}-{smooth.median_ratio.max():.1f}x for the {len(smooth)} whose turn command stayed "
        f"smooth (jitter <= {smooth.median_jitter.max():.3f} rad/s per step: {', '.join(SHORT[c] for c in smooth.ckey)}) and "
        f"{chat.median_ratio.min():.1f}-{chat.median_ratio.max():.1f}x for the {len(chat)} that chattered "
        f"(>= {chat.median_jitter.min():.3f}); the simulator's ranking of controllers only partly holds (Spearman "
        f"{rho_rl:.2f}; MuJoCo {rho_mj:.2f}).",
        "; ".join(f"{SHORT[row.ckey]} {row.median_ratio:.1f}x (n={row.n}, jitter {row.median_jitter:.3f})"
                  for row in T.itertuples()) +
        f"; Spearman real median vs real-like mean {rho_rl:.2f}, vs MuJoCo mean {rho_mj:.2f} (n={len(T)} controllers)",
        "Real error from odometry; the real-like simulator is flat-floor only (1 step delay, 0.18 s wheel lag, wheels "
        "capped at 0.19 m/s). RL v1 is not shown: the current results/classical_vs_rl.md has no v1 row (its Dec 8 "
        "version, commit 1511975, gave real-like slow-path means of 0.40 cm for RL+Lab 8 v1 and 0.53 cm for RL+PP v1). "
        f"Lowest single-run ratio {R.ratio.min():.2f}. A ratio also depends on the denominator: RL+Lab 8 v3 has the "
        f"lowest real median here ({Tk.real_median_cm['rl_lab8_op']:.2f} cm) but a "
        f"{Tk.median_ratio['rl_lab8_op']:.1f}x ratio because it was also very good in simulation. Jitter is "
        "measured on the robot (median per controller, flat-floor runs only; real_jitter pools flat + uneven), so "
        "chatter may be a symptom of the mismatch as much as a cause; "
        f"{T.n.min()}-{T.n.max()} runs per row. Lab 8's 3 bracketed runs are the floor-uncertain sine runs; without "
        f"them its median ratio is {R[(R.ckey == 'lab8') & ~R.run_id.isin(FLOOR_UNCERTAIN)].ratio.median():.1f}x.",
        "Rigor / sim-to-real slide (pairs with real_gap_ladder).")
    (S.OUT / "real_manifest.json").write_text(json.dumps(MANIFEST, indent=1))
    print(f"{len(MANIFEST)} figures; runs {len(r)} ({len(real)} real)")


if __name__ == "__main__":
    main()
