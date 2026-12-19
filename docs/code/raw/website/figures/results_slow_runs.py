"""Every real-robot run on the four slow paths, flat floor, one row per compared controller.

Reads docs/data/runs.csv (one row per logged run) and docs/data/real_slow_flat.csv (the master table)
and writes docs/assets/fig/results-slow-runs.png. Rows are sorted by median RMS (best on top); the
median tick and the right-hand columns are taken from real_slow_flat.csv, and the script checks that
they match a recomputation from runs.csv. The 3 floor-uncertain Lab 8 runs are drawn hollow grey and
left out of the medians (the site's floor rule).

    cd website/figures && ../../.venv-sim/bin/python -B results_slow_runs.py
"""
import csv
from datetime import datetime
from statistics import median

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import webstyle as W

DATA = W.ROOT / "docs" / "data"


def read(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


runs = [r for r in read("runs.csv") if r["env"] == "real" and r["speed"] == "slow"
        and r["floor"] in ("flat", "flat-uncertain")]
TEN = ["lab8", "lab8_tuned", "pp", "pp_tuned", "rl_lab8_dec9", "rl_lab8_op", "rl_lab8_smo", "rl_pp_dec9",
       "rl_pp_op", "rl_pp_smo"]                      # the ten compared controllers (website/analysis/common.py TEN)
SHORT = {"rl_lab8_dec9": "rl_lab8", "rl_pp_dec9": "rl_pp"}   # repository names (the rest are their own key)
table = {r["controller_key"]: r for r in read("real_slow_flat.csv") if r["controller_key"] in TEN}

rows = []
for key, t in table.items():
    rr = [r for r in runs if r["controller_key"] == key and r["floor"] == "flat"]
    unc = [r for r in runs if r["controller_key"] == key and r["floor"] == "flat-uncertain"]
    med = float(t["median_rms_cm"])
    assert abs(median(float(r["rms_cm"]) for r in rr) - med) < 1e-4, key
    assert len(rr) == int(t["runs"]) and sum(r["reached_goal"] == "True" for r in rr) == int(t["goals"]), key
    rows.append(dict(key=key, label=SHORT.get(key, key), runs=rr, uncertain=unc, median=med, n=len(rr),
                     goals=int(t["goals"]), chatters=t["chatters"] == "True"))
rows.sort(key=lambda r: r["median"])
assert sum(r["n"] for r in rows) == 51, "51 slow flat-floor runs of the ten controllers expected"

fig, ax = W.new_fig(1040, 520)
ax.set_xscale("log")
ax.set_xlim(0.45, 70)
ax.set_ylim(len(rows) - 0.5, -0.5)
ax.grid(axis="y", visible=False)
ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r["label"] for r in rows])
ax.tick_params(axis="y", length=0, labelcolor=W.TEXT, labelsize=W.px(13.5))
ax.set_xlabel("RMS error of the tracked point (cm, log scale) · measured by wheel odometry")

for i, r in enumerate(rows):
    if r["chatters"]:
        ax.axhspan(i - 0.46, i + 0.46, color=W.GRID, alpha=0.75, lw=0, zorder=0)
    # dots: small vertical offsets so repeats on one path stay visible
    for j, run in enumerate(sorted(r["runs"], key=lambda x: float(x["rms_cm"]))):
        when = datetime.strptime(run["start_time"], "%Y-%m-%d %H:%M:%S")
        meta = W.controller_meta(run["controller"], when)
        y = i + (0.13 if j % 2 else -0.13) * (1 if len(r["runs"]) > 1 else 0)
        W.mark(ax, [float(run["rms_cm"])], [y], meta, size_px=10)
        if run["reached_goal"] != "True":
            ax.scatter([float(run["rms_cm"])], [y], s=W.px(9) ** 2 * 1.6, marker="x", color=W.TEXT,
                       linewidths=W.px(2), zorder=4)
    for run in r["uncertain"]:
        ax.scatter([float(run["rms_cm"])], [i + 0.26], s=W.px(9) ** 2 * 1.9, marker="o", facecolor="none",
                   edgecolor=W.REF, linewidths=W.px(1.8), zorder=2)
    ax.plot([r["median"]] * 2, [i - 0.36, i + 0.36], color=W.TEXT, lw=W.px(2.4), solid_capstyle="butt", zorder=5)

# right-hand columns: median and goals (text in text colours, never series colours)
tr = ax.get_yaxis_transform()
ax.text(1.02, -0.85, "median", transform=tr, ha="left", va="bottom", fontsize=W.px(12.5), color=W.TEXT2)
ax.text(1.115, -0.85, "reached goal", transform=tr, ha="left", va="bottom", fontsize=W.px(12.5), color=W.TEXT2)
for i, r in enumerate(rows):
    m = r["median"]
    ax.text(1.02, i, f"{m:.1f} cm" if m >= 10 else f"{m:.2f} cm", transform=tr, ha="left", va="center",
            fontsize=W.px(13), color=W.TEXT)
    ax.text(1.115, i, f"{r['goals']} of {r['n']}", transform=tr, ha="left", va="center", fontsize=W.px(13),
            color=W.TEXT2)

lab8 = W.controller_meta("lab8")
handles = [
    Line2D([], [], ls="", marker="o", ms=W.px(9), mfc=W.TEXT2, mec=W.PAPER, mew=W.px(1.5),
           label="one run (colour = family, marker = version)"),
    Line2D([], [], ls="", marker="|", ms=W.px(15), mew=W.px(2.4), color=W.TEXT, label="median"),
    Line2D([], [], ls="", marker="x", ms=W.px(9), mew=W.px(2), color=W.TEXT, label="did not reach the goal"),
    Patch(facecolor=W.GRID, alpha=0.75, label="turn command chatters"),
    Line2D([], [], ls="", marker="o", ms=W.px(9), mfc="none", mec=W.REF, mew=W.px(1.8),
           label="floor uncertain, not counted"),
]
fig.legend(handles=handles, loc="outside upper center", ncols=5, fontsize=W.px(12.5), handletextpad=0.4,
           columnspacing=1.4, frameon=False)
W.save(fig, "results-slow-runs")
