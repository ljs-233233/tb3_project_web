"""Simulation benchmarks + RL training figures (domain prefix: sim_).

    python3 presentation/figures/fig_sim.py            # all figures
    python3 presentation/figures/fig_sim.py training   # one (names: see FIGURES at the bottom)

Every number comes from repo files (results/*.md|csv|json, policies/*.npz, git history)
or from the repo's own simulator code run here (sim/tb3sim, ideal / delayed unicycle on
CPU: cheap and deterministic). Derived tables go to presentation/data/sim_*.csv.
"""
from __future__ import annotations

import io
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = S.ROOT
RES = ROOT / "results"
SIMDIR = ROOT / "sim"
PX = S.pt          # slide px -> points


# ============================================================ data helpers
def git_bytes(commit: str, path: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{commit}:{path}"])


def git_csv(commit: str, path: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(git_bytes(commit, path)))


def _cells(line: str):
    return [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]


def md_table(path, after: str | None = None, nth: int = 0) -> pd.DataFrame:
    """The nth markdown table after the first line containing `after` (any line if None).
    Bold markers are stripped; cells stay strings (use num())."""
    lines = Path(path).read_text().splitlines()
    i = 0
    if after is not None:
        i = next(k for k, l in enumerate(lines) if after in l)
    found = -1
    while i < len(lines):
        if lines[i].lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            found += 1
            hdr = _cells(lines[i])
            rows, j = [], i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append(_cells(lines[j]))
                j += 1
            if found == nth:
                return pd.DataFrame(rows, columns=hdr)
            i = j
        i += 1
    raise ValueError(f"no table #{nth} after {after!r} in {path}")


def num(x):
    """'0.30' -> 0.3, '-93%' -> -93, '100%' -> 100."""
    return float(str(x).replace("%", "").replace("−", "-"))


def note(fig, text, x=0.0, y=0.0, ha="left", va="bottom", size=S.FS["small"], **kw):
    """Small caveat/source line in figure coordinates (TEXT2)."""
    return fig.text(x, y, text, ha=ha, va=va, fontsize=PX(size), color=S.TEXT2, **kw)


def log_ticks(ax, axis="y", vals=None, fmt=None):
    """Plain-number ticks on a log axis (no 10^x)."""
    from matplotlib.ticker import FixedLocator, NullLocator
    vals = vals or [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
    fmt = fmt or (lambda v: f"{v:g}")
    a = ax.yaxis if axis == "y" else ax.xaxis
    lo, hi = (ax.get_ylim() if axis == "y" else ax.get_xlim())
    vals = [v for v in vals if lo * 0.999 <= v <= hi * 1.001]
    a.set_major_locator(FixedLocator(vals))
    a.set_minor_locator(NullLocator())
    (ax.set_yticklabels if axis == "y" else ax.set_xticklabels)([fmt(v) for v in vals])


def repel(ys, min_gap, lo=-np.inf, hi=np.inf):
    """Spread label positions (same units as ys) so neighbours are >= min_gap apart."""
    ys = np.asarray(ys, float)
    order = np.argsort(ys)
    out = ys[order].copy()
    for _ in range(200):
        moved = False
        for i in range(1, len(out)):
            d = out[i] - out[i - 1]
            if d < min_gap:
                shift = (min_gap - d) / 2
                out[i - 1] -= shift
                out[i] += shift
                moved = True
        out = np.clip(out, lo, hi)
        if not moved:
            break
    res = np.empty_like(out)
    res[order] = out
    return res


def fmt_cm(v):
    """0.00995 -> '0.010', 0.0313 -> '0.031', 0.338 -> '0.34', 1.43 -> '1.43'."""
    return f"{v:.3f}" if v < 0.1 else f"{v:.2f}"


def meta(name, when=None):
    return S.controller_meta(name, when)


# Times that pin down which policy file a results table used (see notes/sim.md)
NOV24 = datetime(2026, 11, 24, 12, 52)       # commit 6c32ea0: v1 rl_lab8 / rl_pp
DEC9_TABLE = datetime(2026, 12, 9, 13, 52)   # commit 47dc762: classical_vs_rl.md with the Dec 9 retrain


# ============================================================ 1. training curves
LOGS = [
    # (panel family, key, legend label, source, line style, variant marker key)
    ("rl", "pure", "Pure RL · Nov 23", ("file", "results/rl_pure_training_log.csv"), "-", "base"),
    ("rl_lab8", "v1", "v1 · Nov 24 (20M steps)", ("git", "6c32ea0", "results/rl_lab8_training_log.csv"), ":", "v1"),
    ("rl_lab8", "dec9", "Dec 9 retrain", ("file", "results/rl_lab8_training_log.csv"), "-", "handset"),
    ("rl_lab8", "v5", "v5 · terrain-trained", ("file", "results/rl_lab8_v5_training_log.csv"), "--", "v5"),
    ("rl_pp", "v1", "v1 · Nov 24 (20M steps)", ("git", "6c32ea0", "results/rl_pp_training_log.csv"), ":", "v1"),
    ("rl_pp", "dec9", "Dec 9 retrain", ("file", "results/rl_pp_training_log.csv"), "-", "handset"),
    ("rl_pp", "v5", "v5 · terrain-trained", ("file", "results/rl_pp_v5_training_log.csv"), "--", "v5"),
]
DATASET_OF = {"pure": "old 1000-path bank (5 families)", "v1": "old 1000-path bank (5 families)",
              "dec9": "new 2000-path bank (10 families)", "v5": "new 2000-path bank on the terrain world, DR"}


def load_log(src):
    return git_csv(src[1], src[2]) if src[0] == "git" else pd.read_csv(ROOT / src[1])


def fig_training():
    rows = []
    fig, axes = S.new_fig(1664, 720, 1, 3, sharey=True)
    titles = {"rl": "Pure RL", "rl_lab8": "RL + Lab 8 (residual)", "rl_pp": "RL + pure pursuit (residual)"}
    for ax, fam in zip(axes, ("rl", "rl_lab8", "rl_pp")):
        col = S.FAMILIES[fam]["color"]
        handles = []
        for f, key, label, src, ls, var in LOGS:
            if f != fam:
                continue
            d = load_log(src)
            x = d.steps.to_numpy() / 1e6
            # All robots reset together every 200 steps, so the batch error repeats every 25 PPO
            # iterations (25 x 32 steps = 4 episodes): a 25-iteration moving mean removes that ripple.
            tr = d.err_cm.rolling(25, min_periods=1, center=True).mean().to_numpy()
            ax.plot(x, tr, ls=ls, color=col, lw=PX(2.2), alpha=0.55, zorder=2, solid_capstyle="butt")
            v = d.dropna(subset=["val_rms_cm"])
            mk = S.VARIANTS[var][1]
            msize = 14 if mk != "*" else 20
            zo = 4 if key == "dec9" else 3                                 # Dec 9 on top (it overlaps v5 for RL + PP)
            ax.plot(v.steps / 1e6, v.val_rms_cm, ls=ls, color=col, lw=PX(2.2), zorder=zo)
            ax.scatter(v.steps / 1e6, v.val_rms_cm, s=PX(msize) ** 2, marker=mk, facecolor=col,
                       edgecolor=S.PAPER, linewidths=PX(1.5), zorder=zo + 0.5)
            ib = v.val_rms_cm.idxmin()
            best = v.val_rms_cm[ib]
            ax.scatter([v.steps[ib] / 1e6], [best], s=PX(msize + 14) ** 2, marker="o",
                       facecolor="none", edgecolor=S.TEXT, linewidths=PX(2), zorder=5)
            handles.append(Line2D([], [], color=col, ls=ls, lw=PX(2.2), marker=mk, markersize=PX(msize * 0.8),
                                  markerfacecolor=col, markeredgecolor=S.PAPER,
                                  label=f"{label}\nbest validation {fmt_cm(best)} cm"))
            rows.append(dict(panel=titles[fam], version=key, label=label, training_data=DATASET_OF[key],
                             iterations=len(d), steps_per_iter=int(d.steps.iloc[0]),
                             total_steps=int(d.steps.iloc[-1]), wallclock_s=round(float(d.time_s.iloc[-1]), 1),
                             train_err_first_cm=round(float(d.err_cm.iloc[0]), 4),
                             train_err_max_cm=round(float(d.err_cm.max()), 4),
                             train_err_last10_mean_cm=round(float(d.err_cm.iloc[-10:].mean()), 4),
                             val_first_cm=round(float(v.val_rms_cm.iloc[0]), 4),
                             val_first_at_steps=int(v.steps.iloc[0]),
                             val_best_cm=round(float(best), 5), val_best_at_steps=int(v.steps[ib]),
                             val_last_cm=round(float(v.val_rms_cm.iloc[-1]), 5),
                             reward_first=round(float(d.reward.iloc[0]), 4), reward_last=round(float(d.reward.iloc[-1]), 4),
                             policy_std_first=round(float(d["std"].iloc[0]), 4), policy_std_last=round(float(d["std"].iloc[-1]), 4),
                             episodes_ended_by_failure=int(d.fails.sum()),
                             source=src[1] if src[0] == "file" else f"git show {src[1]}:{src[2]}"))
        ax.set_yscale("log")
        ax.set_ylim(0.006, 40)
        ax.set_xlim(-1, 51)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_title(titles[fam])
        S.clean_axes(ax, "y")
        if fam != "rl":
            ax.legend(handles=handles, loc="upper right", fontsize=PX(20), handlelength=2.4,
                      borderaxespad=0.1, labelspacing=0.55)
        else:
            ax.text(50, 25, "50M steps, 4096 robots in parallel\nbest validation 0.10 cm",
                    ha="right", va="top", fontsize=PX(22), color=S.TEXT2, linespacing=1.4)
    log_ticks(axes[0], "y", [0.01, 0.1, 1, 10])
    axes[0].set_ylabel("tracking error (cm)")
    axes[1].set_xlabel("environment steps (millions)")
    axes[2].text(25, 0.24, "Dec 9 and v5 validation curves coincide", ha="center", va="top",
                 fontsize=PX(20), color=S.TEXT2)
    fig.get_layout_engine().set(w_pad=0.12, wspace=0.03)
    key = [Line2D([], [], color=S.TEXT2, lw=PX(2.2), alpha=0.55, label="training batch (moving avg.)"),
           Line2D([], [], color=S.TEXT2, lw=PX(2.2), marker="o", markersize=PX(11), markeredgecolor=S.PAPER,
                  label="validation RMS"),
           Line2D([], [], color=S.TEXT, lw=0, marker="o", markersize=PX(19), markerfacecolor="none",
                  markeredgewidth=PX(2), label="checkpoint kept")]
    axes[0].legend(handles=key, loc="lower left", fontsize=PX(20), borderaxespad=0.1, handlelength=1.8)
    fig.get_layout_engine().set(rect=(0, 0.095, 1, 0.905))
    note(fig, "PPO in MuJoCo MJX, the training model. Training error = mean distance of the tracked point in each "
              "batch (3 in 4 episodes start mid-path, displaced by σ = 3 cm, 0.25 rad).\nValidation = mean RMS on 20 held-out "
              "paths: pure RL and v1 on the old 5-family generator, Dec 9 and v5 on the 10-family set "
              "(v5: placed on the terrain world).", 0.005, 0.004, linespacing=1.35)
    S.save(fig, "sim_training")
    pd.DataFrame(rows).to_csv(S.DATA / "sim_training_summary.csv", index=False)


# ============================================================ shared: Nov 24 benchmark tables
CC = RES / "controllers_compare.md"
CC_NAMES = {"Lab 8 (k=1)": "lab8", "pure pursuit (tau=0.4, kv=4)": "pp", "pure RL": "rl",
            "RL residual on Lab 8": "rl_lab8", "RL residual on pure pursuit": "rl_pp",
            "Lab 8 (k=8, tuned)": "lab8_k8", "pure pursuit (tau=0.4, kv=8, tuned)": "pp_kv8"}
PAIR_ORDER = ["lab8", "rl_lab8", "pp", "rl_pp", "rl"]        # base, its residual, ..., pure RL last


def cc_meta(c):
    """Controllers of the Nov 24 benchmark (v1 residual policies)."""
    if c == "lab8_k8":
        return dict(meta("lab8"), marker="D", filled=False, label="Lab 8, k = 8 (best of a k grid)")
    if c == "pp_kv8":
        return dict(meta("pp"), marker="D", filled=False, label="Pure pursuit, kv = 8 (best of a grid)")
    m = meta(c, NOV24)
    if c in ("rl_lab8", "rl_pp"):
        m = dict(m, label=m["family_label"] + " (v1)")
    return m


def row_label(ax, y, m, x=-0.03, size=S.FS["tick"], weight="normal"):
    """Controller name on the left of an axis row, with its marker as the colour key."""
    ax.text(x, y, m["label"], transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=PX(size), color=S.TEXT, fontweight=weight)


# ============================================================ 2. MuJoCo benchmark per trajectory
def fig_mujoco_bench():
    t = md_table(CC, "## MuJoCo (MJX): RMS error per trajectory")
    t["key"] = t.controller.map(CC_NAMES)
    t = t.set_index("key")
    cols = ["eight", "star", "sine", "spiral", "average"]
    titles = {"eight": "eight", "star": "star (full size)", "sine": "sine", "spiral": "spiral", "average": "mean of the 4"}
    fig, axes = S.new_fig(1664, 720, 1, 5, sharey=True)
    out = []
    ys = {c: i for i, c in enumerate(PAIR_ORDER)}
    for ax, c in zip(axes, cols):
        for k in PAIR_ORDER:
            m = cc_meta(k)
            v = num(t.loc[k, c])
            S.mark(ax, [v], [ys[k]], m, size_px=19)
            right = v < 1.6
            ax.annotate(f"{v:.2f}", (v, ys[k]), xytext=(PX(16) if right else -PX(16), 0), textcoords="offset points",
                        ha="left" if right else "right", va="center", fontsize=PX(21), color=S.TEXT2)
            out.append(dict(trajectory=c, controller=k, label=m["label"], rms_cm=v))
        ax.set_xscale("log")
        ax.set_xlim(0.0055, 13)
        log_ticks(ax, "x", [0.01, 0.1, 1, 10])
        ax.set_title(titles[c], loc="center" if c != "average" else "center",
                     fontweight="semibold" if c == "average" else "semibold")
        S.clean_axes(ax, "x")
        ax.set_ylim(len(PAIR_ORDER) - 0.5, -0.6)
        ax.tick_params(axis="y", length=0)
        if c == "average":
            ax.set_facecolor(S.PAPER2)
    axes[0].set_yticks(range(len(PAIR_ORDER)), [cc_meta(k)["label"] for k in PAIR_ORDER])
    axes[0].tick_params(axis="y", labelsize=PX(S.FS["tick"]), labelcolor=S.TEXT)
    axes[2].set_xlabel("RMS error of the 0.10 m point (cm, log scale)")
    fig.get_layout_engine().set(rect=(0, 0.06, 1, 0.94), w_pad=0.10, wspace=0.06)
    note(fig, "MuJoCo MJX Burger, |v| ≤ 0.22 m/s, |ω| ≤ 2 rad/s; v1 residual policies (Nov 24); no policy saw these "
              "paths in training. Source: results/controllers_compare.md", 0.005, 0.004)
    S.save(fig, "sim_mujoco_bench")
    pd.DataFrame(out).to_csv(S.DATA / "sim_mujoco_bench.csv", index=False)


# ============================================================ 3. robustness to command delay
def fig_delay():
    t = md_table(CC, "## Robustness: average RMS")
    t["key"] = t.controller.map(CC_NAMES)
    t = t.set_index("key")
    xs = [0, 50, 100, 150]
    cols = ["ideal", "delay 50 ms", "delay 100 ms", "delay 150 ms"]
    fig, ax = S.new_fig(1088, 720)
    ends, out = [], []
    for k in PAIR_ORDER + ["lab8_k8"]:
        m = cc_meta(k)
        ys = [num(t.loc[k, c]) for c in cols]
        ls = "--" if k == "lab8_k8" else "-"
        ax.plot(xs, ys, ls=ls, color=m["color"], lw=PX(3), zorder=2)
        S.mark(ax, xs, ys, m, size_px=17)
        ends.append((ys[-1], m["label"], m))
        out += [dict(controller=k, label=m["label"], delay_ms=x, mean_rms_cm=y, mujoco_cm=num(t.loc[k, "MuJoCo"]))
                for x, y in zip(xs, ys)]
    ax.set_yscale("log")
    ax.set_ylim(0.05, 8)
    log_ticks(ax, "y", [0.05, 0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_xlim(-10, 290)
    ax.set_xticks(xs, ["0\n(ideal)", "50", "100", "150"])
    ax.spines["bottom"].set_bounds(-10, 160)
    S.clean_axes(ax, "y")
    ax.set_xlabel("command delay (ms)", x=0.29)
    ax.set_ylabel("mean RMS error, 4 test paths (cm)")
    # direct labels at the right end, spread in log space
    ly = 10 ** repel(np.log10([e[0] for e in ends]), 0.115)
    for (y0, lab, m), y1 in zip(ends, ly):
        ax.annotate(lab, xy=(150, y0), xytext=(170, y1), textcoords="data", ha="left", va="center",
                    fontsize=PX(22), color=S.TEXT2, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=S.AXIS, lw=PX(1.2), shrinkA=0, shrinkB=PX(9)))
    fig.get_layout_engine().set(rect=(0, 0.12, 1, 0.88))
    note(fig, "Ideal unicycle whose commands arrive 1-3 control steps (50 ms each) late, plus a 25 ms\n"
              "wheel lag (0 = no delay, no lag). v1 residual policies. Source: results/controllers_compare.md",
         0.005, 0.004, linespacing=1.35)
    S.save(fig, "sim_delay")
    pd.DataFrame(out).to_csv(S.DATA / "sim_delay.csv", index=False)


# ============================================================ 4. MuJoCo -> Gazebo
GZ_NAMES = {"Lab 8 (k=1)": "lab8", "pure pursuit (tau=0.4, kv=4)": "pp", "RL + Lab 8": "rl_lab8",
            "RL + pure pursuit": "rl_pp", "pure RL": "rl"}


def gazebo_check():
    """Re-compute every Gazebo run's RMS from its CSV (S.load_run) and compare with the JSON and the md table."""
    import json
    rows = []
    for f in sorted((S.RUNS / "gazebo").glob("*.json")):
        j = json.loads(f.read_text())
        df = S.load_run(f.with_suffix(".csv"))
        r = S.rms(df.err_cm[df.t <= j["ref_duration_s"] + 1e-9])
        rows.append(dict(trajectory=j["trajectory"], controller=j["controller"], ref_duration_s=j["ref_duration_s"],
                         rms_from_csv_cm=round(r, 4), rms_logged_cm=round(j["offset_point_rms_err_cm"], 4),
                         saturated_pct=round(j["saturated_pct"], 1), end_reason=j["end_reason"],
                         policy=Path(j["policy"]).name if j.get("policy") else ""))
    return pd.DataFrame(rows)


def fig_to_gazebo():
    t = md_table(RES / "controllers_gazebo.md")
    t["key"] = t.controller.map(GZ_NAMES)
    t = t.set_index("key")
    chk = gazebo_check()
    avg = chk.groupby("controller").rms_from_csv_cm.mean()
    fig, ax = S.new_fig(1088, 720)
    out = []
    for i, k in enumerate(PAIR_ORDER):
        m = cc_meta(k)
        mj, gz = num(t.loc[k, "MuJoCo average"]), num(t.loc[k, "average"])
        assert abs(avg[k] - gz) < 0.006, (k, avg[k], gz)          # logs reproduce the table
        ax.plot([mj, gz], [i, i], color=m["color"], lw=PX(3), zorder=2, solid_capstyle="butt")
        S.mark(ax, [mj], [i], dict(m, filled=False, marker="o"), size_px=20)
        S.mark(ax, [gz], [i], dict(m, filled=True, marker="o"), size_px=20)
        ratio = gz / mj
        sat = num(t.loc[k, "at v/w limit % (worst)"])
        ax.text(1.02, i, f"×{ratio:.1f}" if ratio < 9.95 else f"×{ratio:.0f}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=PX(24), color=S.TEXT, fontweight="semibold")
        ax.text(1.17, i, f"{sat:.0f}%", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=PX(24), color=S.TEXT2)
        out.append(dict(controller=k, label=m["label"], mujoco_mean_cm=mj, gazebo_mean_cm=gz,
                        gazebo_mean_from_logs_cm=round(float(avg[k]), 4), ratio=round(ratio, 2),
                        gazebo_at_limit_worst_pct=sat))
    ax.text(1.02, -0.62, "Gazebo ÷\nMuJoCo", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=PX(20), color=S.TEXT2, linespacing=1.15)
    ax.text(1.17, -0.62, "at v/ω limit\n(worst run)", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=PX(20), color=S.TEXT2, linespacing=1.15)
    ax.set_xscale("log")
    ax.set_xlim(0.05, 3)
    log_ticks(ax, "x", [0.05, 0.1, 0.2, 0.5, 1, 2])
    ax.set_ylim(len(PAIR_ORDER) - 0.5, -1.25)
    ax.set_yticks(range(len(PAIR_ORDER)), [cc_meta(k)["label"] for k in PAIR_ORDER])
    ax.tick_params(axis="y", length=0, labelcolor=S.TEXT)
    S.clean_axes(ax, "x")
    ax.set_xlabel("mean RMS error, 4 test paths (cm, log scale)")
    key = [Line2D([], [], lw=0, marker="o", markersize=PX(15), markerfacecolor=S.PAPER, markeredgecolor=S.TEXT2,
                  markeredgewidth=PX(2.5), label="MuJoCo (training sim)"),
           Line2D([], [], lw=0, marker="o", markersize=PX(15), markerfacecolor=S.TEXT2, markeredgecolor=S.PAPER,
                  label="Gazebo (ROS 2 node)")]
    ax.legend(handles=key, loc="upper left", ncol=1, fontsize=PX(22),
              borderaxespad=0.1, handletextpad=0.3, labelspacing=0.3)
    fig.get_layout_engine().set(rect=(0, 0.12, 0.80, 0.88))
    note(fig, "Gazebo Classic Burger, the real ROS 2 node, 20 runs, all reached the goal; v1 residual policies.\n"
              "Means re-computed from runs/gazebo logs (pose = /odom) match results/controllers_gazebo.md.",
         0.005, 0.004, linespacing=1.35)
    S.save(fig, "sim_to_gazebo")
    pd.DataFrame(out).to_csv(S.DATA / "sim_to_gazebo.csv", index=False)
    chk.to_csv(S.DATA / "sim_gazebo_runs_check.csv", index=False)


# ============================================================ 5. does the residual help? (held-out paths)
RC = RES / "residual_check.md"
KIND_LABEL = {"figure8": "fig-8", "random": "random", "tight": "tight", "sine": "sine", "spiral": "spiral",
              "all 100": "all"}


def fig_residual_check():
    pairs = [("lab8", "rl_lab8", "## Lab 8 vs RL + Lab 8", "Lab 8 → RL + Lab 8"),
             ("pp", "rl_pp", "## Pure pursuit vs RLPP", "Pure pursuit → RL + pure pursuit")]
    fig = plt.figure(figsize=(16.64, 7.2), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.95])
    axes = [fig.add_subplot(gs[0]), None, fig.add_subplot(gs[2])]
    axes[1] = fig.add_subplot(gs[1], sharey=axes[0])
    out, usage_rows = [], []
    for ax, (base, res, head, title) in zip(axes[:2], pairs):
        t = md_table(RC, head, nth=1)
        col_b, col_r = t.columns[1], t.columns[2]
        mb, mr = meta(base), meta(res, NOV24)
        for i, r in t.iterrows():
            kind = r["kind of path"]
            b, q = num(r[col_b]), num(r[col_r])
            ax.plot([i, i], [b, q], color=S.AXIS, lw=PX(2.5), zorder=1)
            S.mark(ax, [i], [b], mb, size_px=19)
            S.mark(ax, [i], [q], mr, size_px=19)
            ax.annotate(f"{num(r['change']):.0f}%".replace("-", "−"), (i, q), xytext=(0, -PX(16)), textcoords="offset points",
                        ha="center", va="top", fontsize=PX(20), color=S.TEXT2)
            n_paths = 100 if kind.startswith("all") else 20
            wins = round(num(r["wins"]) * n_paths / 100)
            out.append(dict(pair=title, kind=kind, base_cm=b, residual_cm=q, change_pct=num(r["change"]),
                            wins=f"{wins}/{n_paths}"))
        kinds = list(t["kind of path"])
        wins_lab = [f"{KIND_LABEL.get(k, k)}\n{o['wins']}" for k, o in zip(kinds, out[-len(kinds):])]
        ax.set_xticks(range(len(kinds)), wins_lab, fontsize=PX(20))
        ax.axvspan(len(kinds) - 1.5, len(kinds) - 0.5, color=S.PAPER2, zorder=0, lw=0)
        ax.set_xlim(-0.6, len(kinds) - 0.4)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=PX(26))
        S.clean_axes(ax, "y")
        ax.tick_params(axis="x", length=0)
        key = [Line2D([], [], lw=0, marker="o", markersize=PX(14), markerfacecolor=m["color"], markeredgecolor=S.PAPER,
                      label=lab) for m, lab in ((mb, mb["label"]), (mr, mr["family_label"] + " (v1)"))]
        ax.legend(handles=key, loc="upper left", fontsize=PX(21), borderaxespad=0.1, handletextpad=0.2,
                  ncol=2, columnspacing=1.0)
    axes[0].set_ylim(0.004, 30)
    log_ticks(axes[0], "y", [0.01, 0.1, 1, 10])
    plt.setp(axes[1].get_yticklabels(), visible=False)
    axes[0].set_ylabel("mean RMS error (cm, log scale)")
    axes[0].set_xlabel("kind of held-out path · RL wins / paths", fontsize=PX(22))
    axes[1].set_xlabel("kind of held-out path · RL wins / paths", fontsize=PX(22))

    # right: how much of its bound the correction uses (shared test paths)
    ax = axes[2]
    y = 0
    yt, yl = [], []
    for base, res, head, title in pairs:
        u = md_table(RC, head, nth=2)
        m = meta(res, NOV24)
        ax.text(-0.02, y - 0.75, m["family_label"] + " (v1)", ha="left", va="center", fontsize=PX(22),
                color=S.TEXT, fontweight="semibold")
        for _, r in u.iterrows():
            dv, dw, near = num(r["dv / limit"]), num(r["dw / limit"]), num(r["steps near limit"])
            ax.plot([0, max(dv, dw)], [y, y], color=S.GRID, lw=PX(1.5), zorder=0)
            S.mark(ax, [dv], [y], dict(m, marker="o", filled=True), size_px=16)
            S.mark(ax, [dw], [y], dict(m, marker="D", filled=False), size_px=15)
            ax.text(1.04, y, f"{near:.0f}%", transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=PX(21), color=S.TEXT2)
            name = r["trajectory"] + (" (full)" if r["trajectory"] == "star" else "")
            yt.append(y); yl.append(name)
            usage_rows.append(dict(policy=res + " (v1)", trajectory=r["trajectory"], dv_over_bound=dv,
                                   dw_over_bound=dw, steps_at_90pct_of_bound_pct=near))
            y += 1
        y += 1.0
    ax.set_yticks(yt, yl, fontsize=PX(21))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.6, -1.4)
    ax.set_xlim(-0.02, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "bound"])
    S.clean_axes(ax, "x")
    ax.set_title("Size of the RL correction", fontsize=PX(26))
    ax.text(1.04, -1.3, "steps at\n≥90% of\nbound", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=PX(19), color=S.TEXT2, linespacing=1.1)
    ax.set_xlabel("mean |correction| / its bound", fontsize=PX(22))
    key = [Line2D([], [], lw=0, marker="o", markersize=PX(12), markerfacecolor=S.TEXT2, markeredgecolor=S.PAPER,
                  label="Δv (bound 0.05 m/s)"),
           Line2D([], [], lw=0, marker="D", markersize=PX(11), markerfacecolor=S.PAPER, markeredgecolor=S.TEXT2,
                  markeredgewidth=PX(2.5), label="Δω (bound 0.5 rad/s)")]
    ax.legend(handles=key, loc="upper right", fontsize=PX(20), borderaxespad=0.1, handletextpad=0.2,
              bbox_to_anchor=(1.0, 0.93))
    fig.get_layout_engine().set(rect=(0, 0.05, 0.97, 0.95), w_pad=0.08)
    note(fig, "MuJoCo MJX, v1 policies (Nov 24). Left: 100 new paths of the old 5-family generator (seed 7000). "
              "Right: along the 4 shared test paths. Source: results/residual_check.md", 0.005, 0.004)
    S.save(fig, "sim_residual_check")
    pd.DataFrame(out).to_csv(S.DATA / "sim_residual_check.csv", index=False)
    pd.DataFrame(usage_rows).to_csv(S.DATA / "sim_residual_usage.csv", index=False)


# ============================================================ 6. Lab 8 gain vs delay
def lab8_sweep():
    """Lab 8 (k1 = k2 = k, l = 0.10) on the Nov 24 test set (eight, star_full, sine, spiral) on the ideal and
    delayed unicycles of sim/tb3sim/sim.py. Cheap, deterministic; reproduces controllers_compare.md at k = 1, 8."""
    cache = S.DATA / "sim_gain_sweep.csv"
    sys.path.insert(0, str(SIMDIR))
    from tb3sim.runners import Batch, run
    from tb3sim.sim import WHEEL_R, DelayedUnicycle, Unicycle
    from tb3sim.trajectories import load
    names = ["eight", "star_full", "sine", "spiral"]
    b = Batch([load(n) for n in names])
    grid = sorted(set(np.round(np.geomspace(0.25, 16, 25), 4).tolist() + [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0]))
    sims = {"ideal": Unicycle(), "delay 50 ms": DelayedUnicycle(delay=1, lag=0.025),
            "delay 100 ms": DelayedUnicycle(delay=2, lag=0.025), "delay 150 ms": DelayedUnicycle(delay=3, lag=0.025),
            "real-like": DelayedUnicycle(delay=1, lag=0.18, wheel_max=0.19 / WHEEL_R)}
    rows = []
    for sn, sim in sims.items():
        m, _ = run(sim, "lab8", b, params=[(k, k, 0.1) for k in grid])
        for k, per in zip(grid, m["rms_err"] * 100):
            rows.append(dict(model=sn, k=k, mean_rms_cm=float(per.mean()),
                             **{f"{n}_cm": float(x) for n, x in zip(names, per)}))
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def fig_gain_sweep():
    df = lab8_sweep()
    md = md_table(RES / "benchmark_lab8_summary.md", "## Average RMS error over the 4 trajectories")
    ks = [float(c) for c in md.columns[1:]]
    mj = [num(md.iloc[0][c]) for c in md.columns[1:]]
    cc = md_table(CC, "## Robustness: average RMS").set_index("controller")
    # the computed sweep must reproduce the committed table at k = 1 and k = 8
    for key, k in (("Lab 8 (k=1)", 1.0), ("Lab 8 (k=8, tuned)", 8.0)):
        for col, model in (("ideal", "ideal"), ("delay 50 ms", "delay 50 ms"), ("delay 100 ms", "delay 100 ms"),
                           ("delay 150 ms", "delay 150 ms")):
            got = df[(df.model == model) & (df.k == k)].mean_rms_cm.iloc[0]
            assert abs(got - num(cc.loc[key, col])) < 0.006, (key, col, got)
    fig, ax = S.new_fig(1088, 720)
    shades = {"ideal": S.SEQ_BLUE[3], "delay 50 ms": S.SEQ_BLUE[6], "delay 100 ms": S.SEQ_BLUE[9],
              "delay 150 ms": S.SEQ_BLUE[12]}
    ends = []
    for model, col in shades.items():
        d = df[df.model == model].sort_values("k")
        y = d.mean_rms_cm.clip(upper=20)
        ax.plot(d.k, y, color=col, lw=PX(3), zorder=2)
        i = int(np.argmin(d.mean_rms_cm.to_numpy()))
        if i < len(d) - 1:                                            # interior minimum = best usable gain
            ax.scatter([d.k.iloc[i]], [d.mean_rms_cm.iloc[i]], s=PX(15) ** 2, facecolor=S.PAPER, edgecolor=col,
                       linewidths=PX(2.5), zorder=4)
        ends.append((float(y.iloc[-1]), model if model != "ideal" else "ideal unicycle", 16))
    ax.plot(ks, mj, color=S.BLUE, lw=PX(3), zorder=3)
    S.mark(ax, ks, mj, dict(meta("lab8")), size_px=17)
    ends.append((mj[-1], "MuJoCo", 8))
    ax.axvline(1, color=S.AXIS, lw=PX(1.5), zorder=1)
    ax.text(1.06, 14, "Lab 8 default\nk = 1", ha="left", va="top", fontsize=PX(21), color=S.TEXT2, linespacing=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.22, 17)
    ax.set_ylim(0.05, 16)
    log_ticks(ax, "x", [0.25, 0.5, 1, 2, 4, 8, 16])
    log_ticks(ax, "y", [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10])
    S.clean_axes(ax, "y")
    ax.set_xlabel("feedback gain k (k1 = k2, log scale)")
    ax.set_ylabel("mean RMS error, 4 test paths (cm)")
    ly = 10 ** repel(np.log10([e[0] for e in ends]), 0.085)
    for (y0, lab, x0), y1 in zip(ends, ly):
        ax.annotate(lab, xy=(x0, y0), xytext=(19, y1), textcoords="data", ha="left", va="center",
                    fontsize=PX(22), color=S.TEXT2, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=S.AXIS, lw=PX(1.2), shrinkA=0, shrinkB=PX(6)))
    key = [Line2D([], [], lw=0, marker="o", markersize=PX(12), markerfacecolor=S.PAPER, markeredgecolor=S.TEXT2,
                  markeredgewidth=PX(2.5), label="lowest error (best gain)")]
    ax.legend(handles=key, loc="lower left", fontsize=PX(21), borderaxespad=0.1, handletextpad=0.2)
    fig.get_layout_engine().set(rect=(0, 0.13, 0.80, 0.87))
    note(fig, "Lab 8 on eight, full-size star, sine, spiral. MuJoCo dots: results/benchmark_lab8_summary.md.\n"
              "Unicycle curves computed here with sim/tb3sim/sim.py (delay = 1-3 steps + 25 ms wheel lag);\n"
              "they reproduce results/controllers_compare.md at k = 1 and k = 8.", 0.005, 0.004, linespacing=1.3)
    S.save(fig, "sim_gain_sweep")


# ============================================================ main
FIGURES = {
    "training": fig_training,
    "mujoco_bench": fig_mujoco_bench,
    "delay": fig_delay,
    "to_gazebo": fig_to_gazebo,
    "residual_check": fig_residual_check,
    "gain_sweep": fig_gain_sweep,
}

if __name__ == "__main__":
    which = sys.argv[1:] or list(FIGURES)
    for name in which:
        print("figure", name, flush=True)
        FIGURES[name]()
