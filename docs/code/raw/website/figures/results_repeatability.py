"""How much repeat runs of the same configuration differ (real robot).

Reads docs/data/repeatability.csv (one row per configuration = controller version x path x floor) and
writes docs/assets/fig/results-repeatability.png: one dot per configuration that was run 2 or more times,
at its worst ÷ best RMS ratio (log axis), stacked where dots would overlap; median as a dashed reference
line. Floor-uncertain runs are already left out of the CSV (the site's floor rule).

    cd website/figures && ../../.venv-sim/bin/python -B results_repeatability.py
"""
import csv
import math
from datetime import datetime
from statistics import median

from matplotlib.lines import Line2D

import webstyle as W

DATA = W.ROOT / "docs" / "data"
PATHS = {"eight": "figure-eight", "sine": "sine", "spiral": "spiral", "star": "half star", "star_full": "full star",
         "star_round": "rounded star", "sine_slow": "slow sine", "spiral_slow": "slow spiral",
         "star_slow": "slow star", "star_round_slow": "slow rounded star"}
# controller_key in the CSV -> (logged controller name, a time that picks the right policy version)
EARLY, LATE = datetime(2026, 12, 1), datetime(2026, 12, 10)
KEYS = {"rl_pure": ("rl", EARLY), "rl_lab8_v1": ("rl_lab8", EARLY), "rl_pp_v1": ("rl_pp", EARLY),
        "rl_lab8_dec9": ("rl_lab8", LATE), "rl_pp_dec9": ("rl_pp", LATE)}

with open(DATA / "repeatability.csv", newline="") as f:
    TEN = {"lab8", "lab8_tuned", "pp", "pp_tuned", "rl_lab8_dec9", "rl_lab8_op", "rl_lab8_smo", "rl_pp_dec9",
           "rl_pp_op", "rl_pp_smo"}                 # the ten compared controllers (website/analysis/common.py TEN)
    rows = [r for r in csv.DictReader(f) if int(r["runs"]) >= 2 and r["controller_key"] in TEN]
NAMES = {"lab8": "lab8", "lab8_tuned": "lab8_tuned", "pp": "pp", "pp_tuned": "pp_tuned", "rl_pure": "rl_pure",
         "rl_lab8_v1": "rl_lab8 (first version)", "rl_lab8_dec9": "rl_lab8", "rl_lab8_v2": "rl_lab8_v2",
         "rl_lab8_op": "rl_lab8_op", "rl_lab8_smo": "rl_lab8_smo", "rl_pp_v1": "rl_pp (first version)",
         "rl_pp_dec9": "rl_pp", "rl_pp_op": "rl_pp_op", "rl_pp_smo": "rl_pp_smo"}
for r in rows:
    r["ratio"] = float(r["worst_over_best"])
    r["label"] = NAMES.get(r["controller_key"], r["controller_key"])
rows.sort(key=lambda r: r["ratio"])
med = median(r["ratio"] for r in rows)
n2 = sum(r["ratio"] >= 2 for r in rows)
assert len(rows) == 27 and round(med, 1) == 2.3 and n2 == 15, (len(rows), med, n2)

# stack dots that would overlap: bins of 0.06 in log10
stack, pos = {}, []
for r in rows:
    b = round(math.log10(r["ratio"]) / 0.06)
    k = stack.get(b, 0)
    stack[b] = k + 1
    pos.append((r["ratio"], k))

fig, ax = W.new_fig(1000, 260)
ax.set_xscale("log")
ax.set_xlim(0.95, 60)
top = max(k for _, k in pos)
ax.set_ylim(-0.8, top + 2.9)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.grid(axis="y", visible=False)
ax.set_xticks([1, 2, 5, 10, 20, 50])
ax.set_xticklabels(["1×", "2×", "5×", "10×", "20×", "50×"])
ax.set_xlabel("worst run ÷ best run of the same configuration (RMS error, log scale)")

ax.axvspan(2, 60, color=W.GRID, alpha=0.6, lw=0, zorder=0)
ax.text(56, top + 2.35, f"{n2} of {len(rows)} configurations differ by 2× or more", ha="right", va="center",
        fontsize=W.px(12.5), color=W.TEXT2)
ax.axvline(med, color=W.TEXT2, lw=W.px(1.5), ls=(0, (6, 4)), zorder=1)
ax.text(med * 1.04, top + 2.35, f"median {med:.1f}×", ha="left", va="center", fontsize=W.px(12.5),
        color=W.TEXT)

for r, (x, k) in zip(rows, pos):
    name, when = KEYS.get(r["controller_key"], (r["controller_key"], None))
    W.mark(ax, [x], [k], W.controller_meta(name, when), size_px=10)


def note(r, k, text, ha, xt):
    rel = (0.02, 0) if ha == "left" else (0.98, 0)   # leader line starts under the text's near end
    ax.annotate(text, xy=(r["ratio"], k), xytext=(xt, top + 1.25), textcoords="data", ha=ha, va="center", linespacing=1.3,
                fontsize=W.px(12), color=W.TEXT2,
                arrowprops=dict(arrowstyle="-", color=W.TEXT2, lw=W.px(1), shrinkA=W.px(2), shrinkB=W.px(7),
                                relpos=rel))


lo, hi = rows[0], rows[-1]
note(lo, pos[0][1], f"most repeatable:\n{lo['label']}, {PATHS[lo['path']]}, {lo['ratio']:.2f}×", "left", 0.97)
note(hi, pos[-1][1], f"least repeatable:\n{hi['label']}, {PATHS[hi['path']]} (full speed), {hi['ratio']:.1f}×", "right", 55)

fams = ["lab8", "pp", "rl_lab8", "rl_pp", "rl"]
handles = [Line2D([], [], ls="", marker="o", ms=W.px(9), mfc=W.FAMILIES[f]["color"], mec=W.PAPER, mew=W.px(1.5),
                  label=W.FAMILIES[f]["label"]) for f in fams]
leg = fig.legend(handles=handles, loc="outside upper center", ncols=5, fontsize=W.px(12.5), handletextpad=0.3,
                 columnspacing=1.4, title="one dot per configuration run 2+ times · colour = controller family · "
                 "marker = version", title_fontsize=W.px(12.5), frameon=False)
leg.get_title().set_color(W.TEXT2)
W.save(fig, "results-repeatability")
