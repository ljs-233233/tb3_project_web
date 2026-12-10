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

sys.dont_write_bytecode = True          # importing sim/tb3sim must not write __pycache__ outside presentation/
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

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
    ("rl_lab8", "v1", "v1 · Nov 24 ({M}M steps)", ("git", "6c32ea0", "results/rl_lab8_training_log.csv"), ":", "v1"),
    ("rl_lab8", "dec9", "Dec 9 retrain", ("file", "results/rl_lab8_training_log.csv"), "-", "handset"),
    ("rl_lab8", "v5", "v5 · terrain-trained", ("file", "results/rl_lab8_v5_training_log.csv"), "--", "v5"),
    ("rl_pp", "v1", "v1 · Nov 24 ({M}M steps)", ("git", "6c32ea0", "results/rl_pp_training_log.csv"), ":", "v1"),
    ("rl_pp", "dec9", "Dec 9 retrain", ("file", "results/rl_pp_training_log.csv"), "-", "handset"),
    ("rl_pp", "v5", "v5 · terrain-trained", ("file", "results/rl_pp_v5_training_log.csv"), "--", "v5"),
]
MA = 25      # moving-average window (PPO iterations) for the training-batch error, see fig_training
DATASET_OF = {"pure": "old 1000-path bank (5 families)", "v1": "old 1000-path bank (5 families)",
              "dec9": "new 2000-path bank (10 families)", "v5": "new 2000-path bank on the terrain world, DR"}


def load_log(src):
    return git_csv(src[1], src[2]) if src[0] == "git" else pd.read_csv(ROOT / src[1])


def fig_training():
    rows, vals = [], {}
    fig, axes = S.new_fig(1664, 720, 1, 3, sharey=True)
    titles = {"rl": "Pure RL", "rl_lab8": "RL + Lab 8 (residual)", "rl_pp": "RL + pure pursuit (residual)"}
    # unroll length of the pure-RL run (train_rl.py at its commit): robots = steps per iteration / unroll
    unroll = int(re.search(r'"--unroll", type=int, default=(\d+)', git_bytes("3f2d25d", "sim/train_rl.py").decode()).group(1))
    for ax, fam in zip(axes, ("rl", "rl_lab8", "rl_pp")):
        col = S.FAMILIES[fam]["color"]
        handles = []
        for f, key, label, src, ls, var in LOGS:
            if f != fam:
                continue
            d = load_log(src)
            label = label.format(M=round(d.steps.iloc[-1] / 1e6))
            x = d.steps.to_numpy() / 1e6
            # All robots reset together every 200 steps, so the batch error repeats every 25 PPO
            # iterations (25 x 32 steps = 4 episodes): a 25-iteration moving mean removes that ripple.
            # Full windows only (min_periods = window): a shorter window at the ends of a run does not
            # cover whole episodes and draws fake dips / spikes there.
            tr = d.err_cm.rolling(MA, min_periods=MA, center=True).mean().to_numpy()
            ax.plot(x, tr, ls=ls, color=col, lw=PX(2.2), alpha=0.55, zorder=2, solid_capstyle="butt")
            v = d.dropna(subset=["val_rms_cm"])
            vals[(fam, key)] = v.val_rms_cm.to_numpy()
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
        ax.set_xlim(-1, 52.5)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_title(titles[fam])
        S.clean_axes(ax, "y")
        if fam != "rl":
            ax.legend(handles=handles, loc="upper right", fontsize=PX(22), handlelength=2.4,
                      borderaxespad=0.1, labelspacing=0.5)
        else:
            p = rows[-1]
            ax.text(50, 25, f"{p['total_steps'] / 1e6:.0f}M steps, {p['steps_per_iter'] // unroll} robots in "
                            f"parallel\nbest validation {fmt_cm(p['val_best_cm'])} cm",
                    ha="right", va="top", fontsize=PX(22), color=S.TEXT2, linespacing=1.4)
    log_ticks(axes[0], "y", [0.01, 0.1, 1, 10])
    axes[0].set_ylabel("tracking error (cm)")
    axes[1].set_xlabel("environment steps (millions)")
    a, b = vals[("rl_pp", "dec9")], vals[("rl_pp", "v5")]
    gap = 100 * np.max(np.abs(a - b) / a)
    axes[2].text(25, 0.24, f"Dec 9 and v5 validation curves overlap\n(within {np.ceil(gap):.0f}% at every check)",
                 ha="center", va="top", fontsize=PX(22), color=S.TEXT2, linespacing=1.25)
    fig.get_layout_engine().set(w_pad=0.12, wspace=0.03)
    key = [Line2D([], [], color=S.TEXT2, lw=PX(2.2), alpha=0.55, label=f"training batch ({MA}-iteration avg.)"),
           Line2D([], [], color=S.TEXT2, lw=PX(2.2), marker="o", markersize=PX(11), markeredgecolor=S.PAPER,
                  label="validation RMS"),
           Line2D([], [], color=S.TEXT, lw=0, marker="o", markersize=PX(19), markerfacecolor="none",
                  markeredgewidth=PX(2), label="checkpoint kept")]
    axes[0].legend(handles=key, loc="lower left", fontsize=PX(22), borderaxespad=0.1, handlelength=1.8)
    fig.get_layout_engine().set(rect=(0, 0.16, 1, 0.84))
    note(fig, "PPO in MuJoCo MJX, the training model. Training error = mean distance of the tracked point in each "
              "batch;\n3 in 4 episodes start mid-path, displaced by σ = 3 cm and 0.25 rad. Validation = mean RMS on 20 "
              "held-out paths:\npure RL and v1 on the old 5-family generator, Dec 9 and v5 on the 10-family set "
              "(v5: placed on the terrain world).", 0.005, 0.004, linespacing=1.3)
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
        return dict(meta("lab8"), marker="D", filled=False, label="Lab 8, k = 8\n(best gain tried in MuJoCo)")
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
                        ha="left" if right else "right", va="center", fontsize=PX(22), color=S.TEXT2)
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
    fig.get_layout_engine().set(rect=(0, 0.10, 1, 0.90), w_pad=0.10, wspace=0.06)
    note(fig, "MuJoCo MJX Burger (the training model), |v| ≤ 0.22 m/s, |ω| ≤ 2 rad/s; v1 residual policies (Nov 24); "
              "no policy saw these paths in training.\nValues as rounded in the source table "
              "(results/controllers_compare.md, 0.01 cm), so dots at 0.01-0.02 cm are approximate.",
         0.005, 0.004, linespacing=1.3)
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
        out += [dict(controller=k, label=m["label"].replace("\n", " "), delay_ms=x, mean_rms_cm=y, mujoco_cm=num(t.loc[k, "MuJoCo"]))
                for x, y in zip(xs, ys)]
    ax.set_yscale("log")
    ax.set_ylim(0.05, 8)
    log_ticks(ax, "y", [0.05, 0.1, 0.2, 0.5, 1, 2, 5])
    ax.set_xlim(-10, 290)
    ax.set_xticks(xs, ["0\n(ideal)", "50", "100", "150"])
    ax.spines["bottom"].set_bounds(-10, 160)
    S.clean_axes(ax, None)                                  # grid only under the data, not under the labels
    for yv in [0.05, 0.1, 0.2, 0.5, 1, 2, 5]:
        ax.plot([-10, 160], [yv, yv], color=S.GRID, lw=S.pt(1.5), zorder=0)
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
        top = chk[chk.controller == k].saturated_pct.max()
        assert abs(top - sat) < 0.6, (k, top, sat)    # the table's "worst" is the highest share of the 4 runs
        ax.text(1.02, i, f"×{ratio:.1f}" if ratio < 9.95 else f"×{ratio:.0f}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=PX(24), color=S.TEXT, fontweight="semibold")
        ax.text(1.33, i, f"{sat:.0f}%", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=PX(24), color=S.TEXT2)
        out.append(dict(controller=k, label=m["label"], mujoco_mean_cm=mj, gazebo_mean_cm=gz,
                        gazebo_mean_from_logs_cm=round(float(avg[k]), 4), ratio=round(ratio, 2),
                        gazebo_at_limit_max_pct=sat))
    ax.text(1.02, -0.62, "Gazebo ÷\nMuJoCo", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=PX(22), color=S.TEXT2, linespacing=1.15)
    ax.text(1.33, -0.62, "at v/ω limit\n(max of 4 runs)", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=PX(22), color=S.TEXT2, linespacing=1.15)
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
    fig.get_layout_engine().set(rect=(0, 0.16, 0.79, 0.84))
    note(fig, "Gazebo Classic Burger with the real ROS 2 node: 5 controllers × 4 paths, all 20 runs reached the goal.\n"
              "v1 residual policies. Means re-computed from the runs/gazebo logs (pose = /odom) match\n"
              "results/controllers_gazebo.md; the ratios use its 2-decimal means.",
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
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 0.64])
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
                        ha="center", va="top", fontsize=PX(22), color=S.TEXT2)
            n_paths = 100 if kind.startswith("all") else 20
            wins = round(num(r["wins"]) * n_paths / 100)
            out.append(dict(pair=title, kind=kind, base_cm=b, residual_cm=q, change_pct=num(r["change"]),
                            wins=f"{wins}/{n_paths}"))
        kinds = list(t["kind of path"])
        won = [o["wins"].split("/") for o in out[-len(kinds):]]
        if all(a == b for a, b in won):                     # every path won -> one line instead of per-kind counts
            ax.set_xticks(range(len(kinds)), [KIND_LABEL.get(k, k) for k in kinds], fontsize=PX(22))
            ax.set_title(title, fontsize=PX(26), pad=PX(36))
            ax.text(0.5, 1.012, f"RL lower on {won[-1][0]}/{won[-1][1]} paths", transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=PX(22), color=S.TEXT2)
        else:
            wins_lab = [f"{KIND_LABEL.get(k, k)}\n{a}/{b}" for k, (a, b) in zip(kinds, won)]
            ax.set_xticks(range(len(kinds)), wins_lab, fontsize=PX(22))
            ax.set_title(title, fontsize=PX(26))
        ax.axvspan(len(kinds) - 1.5, len(kinds) - 0.5, color=S.PAPER2, zorder=0, lw=0)
        ax.set_xlim(-0.55, len(kinds) - 0.45)
        ax.set_yscale("log")
        S.clean_axes(ax, "y")
        ax.tick_params(axis="x", length=0)
        key = [Line2D([], [], lw=0, marker="o", markersize=PX(14), markerfacecolor=m["color"], markeredgecolor=S.PAPER,
                      label=lab) for m, lab in ((mb, mb["label"]), (mr, mr["family_label"] + " (v1)"))]
        ax.legend(handles=key, loc="upper left", fontsize=PX(22), borderaxespad=0.1, handletextpad=0.2,
                  ncol=1, labelspacing=0.3)
    axes[0].set_ylim(0.004, 70)                               # headroom: the stacked legends sit above the 10 cm line
    log_ticks(axes[0], "y", [0.01, 0.1, 1, 10])
    plt.setp(axes[1].get_yticklabels(), visible=False)
    axes[0].set_ylabel("mean RMS error (cm, log scale)")
    axes[0].set_xlabel("kind of held-out path (20 each)", fontsize=PX(22))
    axes[1].set_xlabel("kind of held-out path (20 each)", fontsize=PX(22))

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
                    fontsize=PX(22), color=S.TEXT2)
            name = r["trajectory"] + (" (full)" if r["trajectory"] == "star" else "")
            yt.append(y); yl.append(name)
            usage_rows.append(dict(policy=res + " (v1)", trajectory=r["trajectory"], dv_over_bound=dv,
                                   dw_over_bound=dw, steps_at_90pct_of_bound_pct=near))
            y += 1
        y += 1.0
    ax.set_yticks(yt, yl, fontsize=PX(22))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y + 1.0, -1.4)                                # band under the rows for the marker key
    ax.set_xlim(-0.02, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "", "0.5", "", "bound"])
    S.clean_axes(ax, "x")
    ax.set_title("Size of the RL correction", fontsize=PX(26), pad=PX(36))
    ax.text(1.04, -0.75, "steps ≥90%", transform=ax.get_yaxis_transform(), ha="left", va="center",
            fontsize=PX(22), color=S.TEXT2)
    ax.text(0.5, 1.012, "4 shared test paths", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=PX(22), color=S.TEXT2)
    ax.set_xlabel("mean |correction| / its bound", fontsize=PX(22))
    key = [Line2D([], [], lw=0, marker="o", markersize=PX(12), markerfacecolor=S.TEXT2, markeredgecolor=S.PAPER,
                  label="Δv (bound 0.05 m/s)"),
           Line2D([], [], lw=0, marker="D", markersize=PX(11), markerfacecolor=S.PAPER, markeredgecolor=S.TEXT2,
                  markeredgewidth=PX(2.5), label="Δω (bound 0.5 rad/s)")]
    ax.legend(handles=key, loc="lower right", fontsize=PX(22), borderaxespad=0.1, handletextpad=0.3,
              labelspacing=0.3, bbox_to_anchor=(1.0, 0.0))
    fig.get_layout_engine().set(rect=(0, 0.10, 0.95, 0.90), w_pad=0.08)
    note(fig, "MuJoCo MJX, v1 policies (Nov 24). Left: 100 new paths from the old 5-family generator (seed 7000), "
              "none used in training.\nRight: steps ≥90% = share of control steps with the correction at ≥ 90% of "
              "its bound. Source: results/residual_check.md", 0.005, 0.004, linespacing=1.3)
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
    ax.axvline(1, color=S.AXIS, lw=PX(1.5), zorder=1)
    ax.text(1.06, 14, "Lab 8 default\nk = 1", ha="left", va="top", fontsize=PX(22), color=S.TEXT2, linespacing=1.2)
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
    key = [Line2D([], [], color=S.BLUE, lw=PX(3), marker="o", markersize=PX(14), markerfacecolor=S.BLUE,
                  markeredgecolor=S.PAPER, label="MuJoCo"),
           Line2D([], [], lw=0, marker="o", markersize=PX(12), markerfacecolor=S.PAPER, markeredgecolor=S.TEXT2,
                  markeredgewidth=PX(2.5), label="best gain")]
    ax.legend(handles=key, loc="upper left", fontsize=PX(22), borderaxespad=0.2, handletextpad=0.4,
              handlelength=1.6)
    fig.get_layout_engine().set(rect=(0, 0.17, 0.80, 0.83))
    note(fig, "Lab 8 on eight, full-size star, sine, spiral. MuJoCo dots: results/benchmark_lab8_summary.md.\n"
              "Unicycle curves computed here with sim/tb3sim/sim.py (delay = 1-3 steps + 25 ms wheel lag);\n"
              "they reproduce results/controllers_compare.md at k = 1 and k = 8.", 0.005, 0.004, linespacing=1.3)
    S.save(fig, "sim_gain_sweep")


# ============================================================ 7. tuned classical vs RL (heat map)
CVR = RES / "classical_vs_rl.md"
CVR_ROWS = ["lab8", "lab8_tuned", "rl_lab8", "rl_lab8_op", "rl_lab8_smo",
            "pp", "pp_tuned", "rl_pp", "rl_pp_op", "rl_pp_smo"]


def fig_classical_vs_rl():
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
    held = md_table(CVR, "## 50 held-out paths").set_index("controller")
    sh_mj = md_table(CVR, "## shared test paths, MuJoCo").set_index("controller")
    sh_rl = md_table(CVR, "## shared test paths, real-like").set_index("controller")
    sl_mj = md_table(CVR, "## slow paths (fit the real wheel speed), MuJoCo").set_index("controller")
    sl_rl = md_table(CVR, "## slow paths (fit the real wheel speed), real-like").set_index("controller")
    # (group, sub-header, table, column)
    cols = [("held", "MuJoCo", held, "MuJoCo RMS cm"), ("held", "delay 50 ms", held, "delay 50 ms RMS cm"),
            ("held", "real-like", held, "real-like RMS cm"),
            ("shared", "MuJoCo", sh_mj, "mean"), ("shared", "real-like", sh_rl, "mean"),
            ("slow", "MuJoCo", sl_mj, "mean"), ("slow", "real-like", sl_rl, "mean")]
    groups = {"held": "50 held-out paths", "shared": "5 shared test paths", "slow": "4 slow paths"}
    gap = 0.38
    xs, x = [], 0.0
    for i, c in enumerate(cols):
        if i and c[0] != cols[i - 1][0]:
            x += gap
        xs.append(x)
        x += 1
    ys, y = [], 0.0
    for i, r in enumerate(CVR_ROWS):
        if r == "pp":
            y += 0.42
        ys.append(y)
        y += 1
    cmap = LinearSegmentedColormap.from_list("seq", S.SEQ_BLUE)
    norm = LogNorm(vmin=1, vmax=100, clip=True)
    fig, ax = S.new_fig(1664, 720)
    out = []
    for (grp, sub, tab, col), x0 in zip(cols, xs):
        strs = [tab.loc[r, col] for r in CVR_ROWS]
        vals = np.array([num(v) for v in strs])
        best = vals.min()
        for r, v_s, v, y0 in zip(CVR_ROWS, strs, vals, ys):
            ratio = v / best
            fc = cmap(norm(ratio))
            ax.add_patch(Rectangle((x0, y0), 1, 1, facecolor=fc, edgecolor=S.PAPER, lw=PX(3), zorder=1))
            lum = np.dot(to_rgb(fc), [0.2126, 0.7152, 0.0722])
            is_best = v == best
            ax.text(x0 + 0.5, y0 + 0.52, v_s, ha="center", va="center", fontsize=PX(22),
                    color="white" if lum < 0.45 else S.TEXT, fontweight="bold" if is_best else "normal", zorder=3)
            if is_best:
                ax.add_patch(Rectangle((x0 + 0.04, y0 + 0.06), 0.92, 0.88, fill=False, edgecolor=S.TEXT,
                                       lw=PX(3), zorder=2))
            out.append(dict(group=groups[grp], model=sub, controller=r, rms_cm=v, ratio_to_best=round(ratio, 3),
                            best=is_best))
        ax.text(x0 + 0.5, -0.2, sub, ha="center", va="bottom", fontsize=PX(22), color=S.TEXT2)
    for g, label in groups.items():
        gx = [x0 for (grp, *_), x0 in zip(cols, xs) if grp == g]
        ax.plot([gx[0] + 0.06, gx[-1] + 0.94], [-0.86, -0.86], color=S.AXIS, lw=PX(1.5), clip_on=False)
        ax.text((gx[0] + gx[-1] + 1) / 2, -0.98, label, ha="center", va="bottom", fontsize=PX(24), color=S.TEXT,
                fontweight="semibold")
    for r, y0 in zip(CVR_ROWS, ys):
        m = meta(r, DEC9_TABLE)
        S.mark(ax, [-0.22], [y0 + 0.5], m, size_px=17, clip_on=False)
        ax.text(-0.45, y0 + 0.52, m["label"], ha="right", va="center", fontsize=PX(22), color=S.TEXT)
    ax.set_xlim(-3.3, xs[-1] + 1.06)
    ax.set_ylim(ys[-1] + 1.02, -1.72)
    ax.axis("off")
    fig.set_layout_engine("none")
    ax.set_position([0.0, 0.21, 1.0, 0.785])
    # colour key, bottom right
    from matplotlib.cm import ScalarMappable
    cax = fig.add_axes([0.745, 0.052, 0.235, 0.024])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([1, 2, 5, 10, 20, 50, 100], labels=["1", "2", "5", "10", "20", "50", "100"])
    cb.ax.tick_params(labelsize=PX(22), length=0, colors=S.TEXT2, pad=PX(3))
    cb.outline.set_visible(False)
    cb.ax.set_title("error ÷ best in its column (log)", fontsize=PX(22), color=S.TEXT2, pad=PX(5),
                    fontweight="normal")
    note(fig, "Mean RMS error (cm), simulation only. Real-like = 50 ms delay + 0.18 s wheel lag + wheels capped at "
              "0.19 m/s\n(measured on the robot; nothing was tuned or trained on it). Held-out = never trained on, but "
              "the v3/v4 RL\nsettings were picked on them. Shared = eight, sine, spiral, half-size star, star_round. "
              "Slow = 4 of\nthose shapes, no wheel above 0.17 m/s. Outlined = best. Source: results/classical_vs_rl.md "
              "(Dec 9)",
         0.005, 0.004, linespacing=1.25)
    S.save(fig, "sim_classical_vs_rl")
    pd.DataFrame(out).to_csv(S.DATA / "sim_classical_vs_rl.csv", index=False)


# ============================================================ 8. what the policy sees (observation vector)
POL = ROOT / "policies"
RLPOL = ROOT / "ros2_ws/src/tb3_tracking/tb3_tracking/rl_policy.py"


def policy_shapes():
    """n_obs and parameter count of each policy file (W0 rows = observation size)."""
    rows = []
    for f in sorted(POL.glob("*.npz")):
        d = np.load(f)
        n = int(d["n_layers"])
        rows.append(dict(file=f.name, n_obs=int(d["W0"].shape[0]), hidden=int(d["W0"].shape[1]),
                         n_out=int(d[f"W{n - 1}"].shape[1]),
                         n_params=int(sum(d[f"W{i}"].size + d[f"b{i}"].size for i in range(n))),
                         base=str(d["base"]) if "base" in d else "none",
                         dv=float(d["dv"]) if "dv" in d else np.nan, dw=float(d["dw"]) if "dw" in d else np.nan,
                         obs_version=int(d["obs_version"]) if "obs_version" in d else 1))
    return pd.DataFrame(rows)


def fig_obs_vector():
    src = RLPOL.read_text()
    look = eval(re.search(r"LOOKAHEAD = (\([^)]*\))", src).group(1))
    assert look == (0, 2, 4, 6, 8, 12, 16, 20)
    shp = policy_shapes()
    shp.to_csv(S.DATA / "sim_policy_shapes.csv", index=False)
    n_pure = int(shp.loc[shp.file == "rl_pure.npz", "n_obs"].iloc[0])
    n_res = int(shp.loc[shp.file == "rl_lab8.npz", "n_obs"].iloc[0])
    n_ter = int(shp.loc[shp.file == "rl_lab8_v5.npz", "n_obs"].iloc[0])
    segs = [  # name, size, scale note, optional (None / 'residual' / 'terrain')
        ("error now", 2, "fwd, left ×20, clipped to ±5", None),
        ("reference ahead: 8 points, 0 to 1 s", 2 * len(look), "fwd ×5  |  left ×5", None),
        ("ref. velocity", 3, "÷ limits", None),
        ("last cmd", 2, "÷ limits", None),
        ("base cmd", 2, "÷ limits", "residual"),
        ("IMU tilt", 2, "×5", "terrain"),
        ("odom v, ω", 2, "÷ limits", "terrain"),
    ]
    sizes = np.cumsum([0] + [z for _, z, _, _ in segs])
    assert sizes[4] == n_pure and sizes[5] == n_res and sizes[7] == n_ter, (sizes, n_pure, n_res, n_ter)
    W, H = 1664, 600
    fig = plt.figure(figsize=(W / 100, H / 100))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    x0, cw, y0, ch = 36, (W - 72) / n_ter, 446, 50
    fills = ["#DDDAD2", S.PAPER2, "#DDDAD2", S.PAPER2, S.PAPER, S.PAPER, S.PAPER]
    for (name, z, sc, opt), a, fc in zip(segs, sizes[:-1], fills):
        xa, xb = x0 + a * cw, x0 + (a + z) * cw
        for k in range(z):                                    # one cell = one number
            ax.add_patch(Rectangle((xa + k * cw, y0), cw, ch, facecolor=fc, edgecolor=S.PAPER if not opt else S.GRID,
                                   lw=PX(2), zorder=1))
        ax.add_patch(Rectangle((xa, y0), xb - xa, ch, fill=False, edgecolor=S.TEXT2 if opt else S.AXIS,
                               lw=PX(2), ls=(0, (4, 3)) if opt else "-", zorder=2))
        ax.text((xa + xb) / 2, y0 + ch + 12, name, ha="center", va="bottom", fontsize=PX(22), color=S.TEXT)
        if z == 16:                                           # split the path-ahead block into its two halves
            ax.plot([xa + 8 * cw] * 2, [y0, y0 + ch], color=S.AXIS, lw=PX(2), zorder=2)
            ax.text(xa + 4 * cw, y0 + ch / 2, "forward offsets", ha="center", va="center", fontsize=PX(22),
                    color=S.TEXT2, zorder=3)
            ax.text(xa + 12 * cw, y0 + ch / 2, "left offsets", ha="center", va="center", fontsize=PX(22),
                    color=S.TEXT2, zorder=3)
            ax.text((xa + xb) / 2, y0 - 10, "each ×5, clipped to ±5", ha="center", va="top", fontsize=PX(22),
                    color=S.TEXT2)
        else:
            ax.text((xa + xb) / 2, y0 + ch / 2, str(z), ha="center", va="center", fontsize=PX(22), color=S.TEXT2,
                    zorder=3)
            first = a == 0                                    # long note: start it at the bar edge
            ax.text(xa if first else (xa + xb) / 2, y0 - 10, sc, ha="left" if first else "center", va="top",
                    fontsize=PX(22), color=S.TEXT2)
    # which policies read how much of it
    brackets = [(n_pure, f"pure RL: {n_pure} numbers"),
                (n_res, f"residual RL on a flat floor (v1 to v4, Dec 9): {n_res}"),
                (n_ter, f"residual RL trained on terrain (v5): {n_ter}")]
    for j, (n, lab) in enumerate(brackets):
        yb = 392 - 37 * j
        xe = x0 + n * cw
        ax.plot([x0, xe], [yb, yb], color=S.TEXT2, lw=PX(2))
        for xx in (x0, xe):
            ax.plot([xx, xx], [yb, yb + 9], color=S.TEXT2, lw=PX(2))
        ax.text(xe - 4, yb - 5, lab, ha="right", va="top", fontsize=PX(22), color=S.TEXT2)
    ax.text(x0, H - 14, "What the policy sees each 50 ms step (one cell = one number, all in the robot's frame)",
            ha="left", va="top", fontsize=PX(24), color=S.TEXT, fontweight="semibold")

    # network and command path
    yc, bh = 200, 76

    def box(xa, w, text, dashed=False, fc=S.PAPER2, y=yc):
        ax.add_patch(FancyBboxPatch((xa, y - bh / 2), w, bh, boxstyle="round,pad=0,rounding_size=10",
                                    facecolor=fc, edgecolor=S.TEXT2 if dashed else S.AXIS, lw=PX(2),
                                    ls=(0, (4, 3)) if dashed else "-"))
        ax.text(xa + w / 2, y, text, ha="center", va="center", fontsize=PX(22), color=S.TEXT, linespacing=1.2)
        return xa, xa + w

    def arrow(xa, ya, xb, yb):
        ax.annotate("", xy=(xb, yb), xytext=(xa, ya),
                    arrowprops=dict(arrowstyle="-|>", color=S.TEXT2, lw=PX(2), mutation_scale=PX(22),
                                    shrinkA=0, shrinkB=0))

    hid = int(shp.loc[shp.file == "rl_lab8.npz", "hidden"].iloc[0])
    npar = int(shp.loc[shp.file == "rl_lab8.npz", "n_params"].iloc[0])
    widths = [166, 116, 116, 116, 136, 244, 264, 160]          # slide px; 38 px gaps hold the arrows
    texts = [f"observation\n{n_pure}, {n_res} or {n_ter}", f"{hid}\ntanh", f"{hid}\ntanh", "2\nlinear",
             "clip to\n[−1, 1]", "residual: base cmd\n+ (dv·a₁, dw·a₂)", "clip to |v| ≤ 0.22 m/s,\n|ω| ≤ 2.0 rad/s",
             "(v, ω) to\nthe wheels"]
    starts = 36 + np.concatenate([[0], np.cumsum(np.array(widths[:-1]) + 38)])
    b = [box(xs, w, t, fc=S.PAPER if j == len(widths) - 1 else S.PAPER2)
         for j, (xs, w, t) in enumerate(zip(starts, widths, texts))]
    for (_, e), (s_, _) in zip(b[:-1], b[1:]):
        arrow(e + 3, yc, s_ - 3, yc)
    ax.text((b[1][0] + b[3][1]) / 2, yc + bh / 2 + 8, f"actor network: {npar:,} weights ({n_res} inputs)",
            ha="center", va="bottom", fontsize=PX(22), color=S.TEXT2)
    yb_ = yc - 106                                            # base controller feeds the sum
    xm = (b[5][0] + b[5][1]) / 2
    box(xm - 132, 264, "base controller\nLab 8 or pure pursuit", dashed=True, fc=S.PAPER, y=yb_)
    arrow(xm, yb_ + bh / 2 + 2, xm, yc - bh / 2 - 2)
    ax.text(b[6][0] + 14, yb_, "pure RL instead: v = 0.22·a₁, ω = 2.0·a₂.\n"
                       "Each policy file stores its own dv, dw\n(v1: 0.05 m/s, 0.5 rad/s).",
            ha="left", va="center", fontsize=PX(22), color=S.TEXT2, linespacing=1.25)
    ax.text(36, 6, "Source: rl_policy.py in ros2_ws/src/tb3_tracking\n(observe, command, mlp); weight "
                   "shapes from policies/*.npz.", ha="left", va="bottom", fontsize=PX(22), color=S.TEXT2,
            linespacing=1.25)
    S.save(fig, "sim_obs_vector")


# ============================================================ 9. the training paths (dataset.py)
def dataset_paths(n_show=3):
    """The first n_show paths of each family exactly as train_rl.py draws them (dataset.make_bank(200, seed=2000)
    -> make_set: family i uses default_rng(2000 + 100 i), paths drawn in order), plus per-family stats of all 200."""
    sys.path.insert(0, str(SIMDIR))
    from tb3sim import dataset as D
    shown, stats = {}, []
    for i, fam in enumerate(D.FAMILIES):
        rng = np.random.default_rng(2000 + 100 * i)
        trajs = [D.make(fam, rng) for _ in range(200)]
        shown[fam] = trajs[:n_show]
        f = [D.features(t) for t in trajs]
        grp = next(g for g, fams in D.GROUPS.items() if fam in fams)
        stats.append(dict(group=grp, family=fam, n_paths=len(trajs),
                          mean_duration_s=np.mean([x["dur"] for x in f]),
                          mean_length_m=np.mean([x["length"] for x in f]),
                          mean_speed_moving_mps=np.mean([x["speed"] for x in f]),
                          mean_turn_rate_radps=np.mean([x["turn"] for x in f]),
                          mean_time_stopped_pct=np.mean([x["stopped"] for x in f]),
                          max_duration_s=np.max([x["dur"] for x in f])))
    st = pd.DataFrame(stats)
    st.to_csv(S.DATA / "sim_dataset_stats.csv", index=False, float_format="%.4g")
    return D, shown, st


def fig_dataset():
    D, shown, st = dataset_paths()
    fig = plt.figure(figsize=(16.64, 7.2), layout="constrained")
    sub = fig.subfigures(3, 1, height_ratios=[1, 1, 0.33], hspace=0.0)
    shades = ["#2B2F3A", "#7B808C", "#B4B7BE"]
    heads = {"smooth": "Smooth: the heading changes continuously, the robot never stops to turn",
             "corner": "Corner: straight or curved pieces meeting at sharp corners, where the reference stops"}
    for sf, (grp, fams) in zip(sub[:2], D.GROUPS.items()):
        axes = sf.subplots(1, 5)
        sf.suptitle(heads[grp], x=0.005, ha="left", fontsize=PX(24), color=S.TEXT, fontweight="semibold")
        for ax, fam in zip(axes, fams):
            for j, t in reversed(list(enumerate(shown[fam]))):
                ax.plot(t[:, 0], t[:, 1], color=shades[j], lw=PX(3.2 if j == 0 else 2.4), zorder=2 + (j == 0),
                        solid_capstyle="round")
            ax.scatter([0], [0], s=PX(15) ** 2, color=S.TEXT, edgecolor=S.PAPER, linewidths=PX(2), zorder=5,
                       clip_on=False)
            allp = np.concatenate([t[:, :2] for t in shown[fam]])
            (xa, ya), (xb, yb) = allp.min(0), allp.max(0)
            w, h = xb - xa, yb - ya
            Wt = 1.08 * w
            Ht = max(1.32 * h, 0.38 * Wt)                       # equal aspect; room under the paths for a bar
            top = max(0.06 * Ht, 0.35 * (Ht - h))
            bot = Ht - h - top
            ax.set_xlim(xa - 0.04 * w, xb + 0.04 * w)
            ax.set_ylim(ya - bot, yb + top)
            ax.set_aspect("equal", adjustable="box")
            ax.set_anchor("NW")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            L = max([v for v in (0.25, 0.5, 1.0, 2.0) if v <= 0.36 * Wt] or [0.25])
            xbar, ybar = xb + 0.04 * w - 0.02 * Wt - L, ya - bot / 2
            ax.plot([xbar, xbar + L], [ybar, ybar], color=S.TEXT, lw=PX(3), solid_capstyle="butt", zorder=6)
            ax.annotate(f"{L:g} m", xy=(xbar, ybar), xytext=(-PX(10), 0), textcoords="offset points", ha="right",
                        va="center", fontsize=PX(22), color=S.TEXT2, zorder=6, annotation_clip=False)
            r = st.set_index("family").loc[fam]
            ax.set_title(fam, loc="left", fontsize=PX(24), color=S.TEXT, pad=PX(30))
            ax.text(0.0, 1.0, f"mean {r.mean_duration_s:.0f} s, {r.mean_length_m:.1f} m (all 200)",
                    transform=ax.transAxes, ha="left", va="bottom", fontsize=PX(22), color=S.TEXT2)
    note(sub[2], "First 3 of the 200 training paths of each family (darkest = first), drawn exactly as train_rl.py "
                 "does (dataset.py, seed 2000).\nAll start at the dot, heading right. Each path has random limits: "
                 "top speed 0.10-0.20 m/s, turn rate 0.8-1.5 rad/s.\nThis 2000-path set trained the Dec 9, v3, v4 and "
                 "v5 policies; pure RL and v1 used an older bank (5 families × 200).", 0.005, 0.03, linespacing=1.3)
    S.save(fig, "sim_dataset")


def _draw_paths_bare(ax, trajs):
    """Lines and a start dot only (darkest = first path), equal aspect, no axes or text."""
    shades = ["#2B2F3A", "#7B808C", "#B4B7BE"]
    for j, t in reversed(list(enumerate(trajs))):
        ax.plot(t[:, 0], t[:, 1], color=shades[j], lw=PX(3.2 if j == 0 else 2.4), zorder=2 + (j == 0),
                solid_capstyle="round", clip_on=False)
    ax.scatter([0], [0], s=PX(15) ** 2, color=S.TEXT, edgecolor=S.PAPER, linewidths=PX(2), zorder=5,
               clip_on=False)
    allp = np.concatenate([t[:, :2] for t in trajs])
    (xa, ya), (xb, yb) = allp.min(0), allp.max(0)
    m = 0.04 * max(xb - xa, yb - ya)
    ax.set_xlim(xa - m, xb + m)
    ax.set_ylim(ya - m, yb + m)
    ax.set_aspect("equal", adjustable="box")
    ax.set_anchor("C")
    ax.set_axis_off()


def fig_dataset_bare():
    """The same paths as fig_dataset with no text at all: no headers, names, stats, scale bars or note.
    Top row = the 5 smooth families, bottom row = the 5 corner families, in dataset.py's order; each panel
    has its own scale. Lines and start dots only (for a slide where the speaker names the families)."""
    D, shown, _ = dataset_paths()
    fig = plt.figure(figsize=(16.64, 7.2))
    gs = fig.add_gridspec(2, 5, left=0.012, right=0.988, top=0.975, bottom=0.025, wspace=0.14, hspace=0.16)
    for r, (grp, fams) in enumerate(D.GROUPS.items()):
        for c, fam in enumerate(fams):
            _draw_paths_bare(fig.add_subplot(gs[r, c]), shown[fam])
    S.save(fig, "sim_dataset_bare")


def fig_dataset_panels():
    """Each family of fig_dataset_bare as its own image, cropped to the drawing:
    out/sim_dataset_panels/<group>_<n>_<family>.png (n = position in the row). Same line widths and
    per-panel scale as in the combined figure (each drawn in a cell of the same size), at 4x for enlarging."""
    D, shown, _ = dataset_paths()
    cell_w = 16.64 * 0.976 / (5 + 4 * 0.14)          # the combined figure's grid cell, inches
    cell_h = 7.2 * 0.95 / (2 + 0.16)
    for grp, fams in D.GROUPS.items():
        for c, fam in enumerate(fams, 1):
            fig = plt.figure(figsize=(cell_w, cell_h))
            _draw_paths_bare(fig.add_axes([0, 0, 1, 1]), shown[fam])
            S.save(fig, f"sim_dataset_panels/{grp}_{c}_{fam}", bbox_inches="tight", pad_inches=0.04, dpi=400)


# ============================================================ 10. Optuna searches (optional)
OPTUNA = [  # panel, file, controller key for colour, label, base key (dashed 'alone' line) or None
    ("fresh", "optuna_lab8.md", "rl_lab8", "RL + Lab 8", "lab8"),
    ("fresh", "optuna_pp.md", "rl_pp", "RL + pure pursuit", "pp"),
    ("late", "optuna_late_lab8.md", "rl_lab8", "RL + Lab 8", "lab8"),
    ("late", "optuna_late_pp.md", "rl_pp", "RL + pure pursuit", "pp"),
    ("classical", "optuna_classical_lab8.md", "lab8", "Lab 8 gains", None),
    ("classical", "optuna_classical_pp.md", "pp", "Pure pursuit gains", None),
]


def fig_optuna():
    panels = {"fresh": "RL settings, fresh pose", "late": "RL settings, late pose",
              "classical": "Classical gains"}
    sub = {"fresh": "16 trials × 8M steps, 50 tuning paths", "late": "16 trials × 8M steps, 50 tuning paths",
           "classical": "60 trials, 500 of the 2000 training paths"}
    fig, axes = S.new_fig(1664, 720, 1, 3, sharey=True)
    ax_of = dict(zip(panels, axes))
    rows = []
    for panel, fname, key, lab, base in OPTUNA:
        ax = ax_of[panel]
        txt = (RES / fname).read_text()
        t = md_table(RES / fname)
        trial = t.iloc[:, 0].str.extract(r"^(\d+)")[0].astype(int)
        score = t["score"].map(num)
        d = pd.DataFrame(dict(trial=trial, score=score)).sort_values("trial")
        d["best_so_far"] = d.score.cummin()
        m = meta(key)
        col = m["color"]
        ax.scatter(d.trial[d.trial > 0], d.score[d.trial > 0], s=PX(11) ** 2, color=col, edgecolor=S.PAPER,
                   linewidths=PX(1.5), zorder=3)
        t0 = d[d.trial == 0].iloc[0]
        ax.scatter([0], [t0.score], s=PX(15) ** 2, facecolor=S.PAPER, edgecolor=col, linewidths=PX(2.5), zorder=4)
        ax.step(d.trial, d.best_so_far, where="post", color=col, lw=PX(3), zorder=2)
        bi = d.score.idxmin()
        ax.annotate(f"{d.score.min():.3f}", (d.trial.max(), d.score.min()), xytext=(PX(14), 0),
                    textcoords="offset points", ha="left", va="center", fontsize=PX(22), color=S.TEXT2)
        alone = None
        if base:
            alone = float(re.search(r"Base controller alone:.*\(score ([0-9.]+)\)", txt).group(1))
            bm = meta(base)
            ax.axhline(alone, color=bm["color"], lw=PX(2), ls=(0, (5, 3)), zorder=1)
        best_trial = int(d.trial[bi])
        rows.append(dict(study=fname, panel=panel, controller=lab, n_trials=len(d), trial0_score=float(t0.score),
                         best_trial=best_trial, best_score=float(d.score.min()), base_alone_score=alone))
    for panel, ax in ax_of.items():
        ax.set_title(panels[panel], fontsize=PX(26), pad=PX(36))
        ax.text(0.0, 1.012, sub[panel], transform=ax.transAxes, ha="left", va="bottom", fontsize=PX(22),
                color=S.TEXT2)
        ax.set_yscale("log")
        S.clean_axes(ax, "y")
        n = 60 if panel == "classical" else 16
        ax.set_xlim(-1.5, n * 1.2)
        ax.set_xticks([0, 15, 30, 45, 60] if n == 60 else [0, 5, 10, 15])
        ax.set_xlabel("trial number")
        keys = [k for p_, _, k, l, _ in OPTUNA if p_ == panel]
        labs = [l for p_, _, k, l, _ in OPTUNA if p_ == panel]
        hand = [Line2D([], [], color=meta(k)["color"], lw=PX(3), marker="o", markersize=PX(10),
                       markeredgecolor=S.PAPER, label=l) for k, l in zip(keys, labs)]
        bases = [b for p_, _, k, l, b in OPTUNA if p_ == panel and b]
        hand += [Line2D([], [], color=meta(b)["color"], lw=PX(2), ls=(0, (5, 3)), label=f"{meta(b)['label']} alone")
                 for b in bases]
        ax.legend(handles=hand, loc="lower left" if panel == "classical" else "upper right", fontsize=PX(22),
                  handletextpad=0.4, borderaxespad=0.2, handlelength=1.8)
    axes[0].set_ylim(0.03, 12)
    log_ticks(axes[0], "y", [0.03, 0.1, 0.3, 1, 3, 10])
    axes[0].set_ylabel("score (≈ cm, lower is better)")
    key = [Line2D([], [], lw=0, marker="o", markersize=PX(13), markerfacecolor=S.PAPER, markeredgecolor=S.TEXT2,
                  markeredgewidth=PX(2.5), label="trial 0: starting settings (RL v2, classical untuned)"),
           Line2D([], [], color=S.TEXT2, lw=PX(3), label="best so far")]
    fig.legend(handles=key, loc="lower right", ncol=1, fontsize=PX(22), bbox_to_anchor=(1.0, 0.0),
               handletextpad=0.4, borderaxespad=0.3)
    fig.get_layout_engine().set(rect=(0, 0.15, 1, 0.85), w_pad=0.06)
    note(fig, "Score = mean RMS error (cm) in MuJoCo and on a delayed robot (late pose: a\n"
              "Gazebo-like stand-in) + 20 × turn jitter above 1.3× the base's (lower = better).\n"
              "Source: results/optuna_*.md", 0.005, 0.004, linespacing=1.3)
    S.save(fig, "sim_optuna")
    pd.DataFrame(rows).to_csv(S.DATA / "sim_optuna.csv", index=False)


# ============================================================ main
FIGURES = {
    "training": fig_training,
    "mujoco_bench": fig_mujoco_bench,
    "delay": fig_delay,
    "to_gazebo": fig_to_gazebo,
    "residual_check": fig_residual_check,
    "gain_sweep": fig_gain_sweep,
    "classical_vs_rl": fig_classical_vs_rl,
    "obs_vector": fig_obs_vector,
    "dataset": fig_dataset,
    "dataset_bare": fig_dataset_bare,
    "dataset_panels": fig_dataset_panels,
    "optuna": fig_optuna,
}

if __name__ == "__main__":
    which = sys.argv[1:] or list(FIGURES)
    for name in which:
        print("figure", name, flush=True)
        FIGURES[name]()
