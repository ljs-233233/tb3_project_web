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
    g = (r.groupby(["env", "trajectory", "ckey"], sort=True)
         .agg(label=("label", "first"), family=("family", "first"), n=("rms_cm", "size"),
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
            for (_, run), dy in zip(cell.iterrows(), offs):
                S.mark(ax, run.rms_cm, i + dy, m, size_px=17)
                if not run.reached_goal:
                    fail_mark(ax, run.rms_cm, i + dy, size_px=19)
                if flag and run.run_id in flag:
                    ax.annotate(flag[run.run_id], (run.rms_cm, i + dy), xytext=(14, 0), textcoords="offset points",
                                fontsize=S.pt(S.FS["small"]), color=S.TEXT2, va="center", ha="left")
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
    return slow_grid(r, "real_flat", "real_slow_flat", sims["slow_reallike"], "flat floor · Dec 8–9")


def fig_slow_uneven(r, sims):
    flag = {rid: "*" for rid in UNEVEN_BY_IMU}
    p = slow_grid(r, "real_uneven", "real_slow_uneven", sims["slow_reallike"],
                  "uneven terrain · Dec 9 · * logged in runs/real, terrain inferred from IMU pitch",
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
    fig.text(0.004, 0.012, "nominal-speed paths · residual RL = the Nov 24 (v1) policies used in both simulators",
             fontsize=S.pt(S.FS["small"]), color=S.TEXT2, ha="left", va="bottom")
    pd.DataFrame(table).to_csv(S.DATA / "real_gap_ladder.csv", index=False, float_format="%.3f")
    return S.save(fig, "real_gap_ladder"), pd.DataFrame(table)
