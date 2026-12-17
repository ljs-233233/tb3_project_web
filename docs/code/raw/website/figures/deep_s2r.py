"""Sim-to-real deep dive: two figures.

s2r-predictions.png  per controller version (slow paths, flat floor): the real robot's median RMS error and
                     turn jitter (with the range of runs) next to what MuJoCo, the team's real-like model and
                     the model identified from the robot logs predict for the same controller.
s2r-delay.png        how late the turn command takes effect, per environment (fitted delay + lag).

Data: docs/data/real_slow_flat.csv, jitter.csv, plant_id.csv (website/analysis/). Run from website/figures:
    ../../.venv-sim/bin/python -B deep_s2r.py
"""
import numpy as np
from matplotlib.lines import Line2D

from deep_common import CHATTER, SHORT, SMOOTH, W, check_groups, csv, meta

SIM_STYLE = {  # simulator markers: neutral inks, never a family colour
    "identified": dict(marker="D", face=W.TEXT, edge=W.TEXT, size=6.5,
                       label="Identified model (fitted to the robot logs for this site)"),
    "reallike": dict(marker="^", face=W.REF, edge=W.REF, size=7.5, label="Team's real-like model"),
    "mujoco": dict(marker="o", face="none", edge=W.TEXT2, size=7, label="MuJoCo (the training simulator)"),
}
SUB = {"real": 0.30, "identified": 0.10, "reallike": -0.10, "mujoco": -0.30}   # sub-row offsets within a row


def rows():
    """[(kind, key, y)] top to bottom: a header row, then its controllers."""
    out, y = [], 0.0
    for head, keys in (("Smooth on the robot", SMOOTH), ("Chatters on the robot", CHATTER)):
        out.append(("head", head, y)); y -= 0.85
        for k in keys:
            out.append(("ctrl", k, y)); y -= 1.0
        y -= 0.15
    return out


def sim_mark(ax, x, y, st):
    ax.scatter([x], [y], s=W.px(st["size"]) ** 2 * 1.9, marker=st["marker"], facecolor=st["face"],
               edgecolor=st["edge"], linewidths=W.px(1.6), zorder=4)


def predictions():
    rsf = csv("real_slow_flat").set_index("controller_key")
    jit = csv("jitter")
    check_groups(jit)
    jf = jit[jit.floor == "flat"].set_index("controller_key")
    R = rows()

    fig, axs = W.new_fig(1060, 520, 1, 2, sharey=True, gridspec_kw=dict(width_ratios=[1.32, 1.0]))
    panels = [
        (axs[0], dict(real=("median_rms_cm", "min_rms_cm", "max_rms_cm"), identified="identified_pred_cm",
                      reallike="reallike_pred_cm", mujoco="mujoco_pred_cm"), rsf,
         "Tracking error, RMS (cm, log scale)", (0.003, 90), [0.01, 0.1, 1, 10]),
        (axs[1], dict(real=("jitter_median", "jitter_min", "jitter_max"), identified="sim_identified",
                      reallike="sim_reallike", mujoco="sim_mujoco"), jf,
         "Turn-command jitter (rad/s per 50 ms step, log scale)", (0.0055, 0.42), [0.01, 0.03, 0.1, 0.3]),
    ]
    for ax, cols, df, xlabel, xlim, ticks in panels:
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.grid(False)
        ax.grid(True, axis="x")
        ax.set_xlabel(xlabel)
        for kind, key, y in R:
            if kind != "ctrl":
                continue
            m = meta(key)
            med, lo, hi = (float(df.loc[key, c]) for c in cols["real"])
            yr = y + SUB["real"]
            ax.plot([lo, hi], [yr, yr], color=m["color"], lw=W.px(2.2), alpha=0.5, solid_capstyle="round", zorder=2)
            W.mark(ax, [med], [yr], m, size_px=8.5)
            for s in ("identified", "reallike", "mujoco"):
                sim_mark(ax, float(df.loc[key, cols[s]]), y + SUB[s], SIM_STYLE[s])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        # a hairline between the two groups
        yb = [y for kind, _, y in R if kind == "head"][1] + 0.55
        ax.axhline(yb, color=W.AXIS, lw=W.px(1), zorder=1)

    ax = axs[0]
    ys = [y for _, _, y in R]
    labels = []
    for kind, key, y in R:
        labels.append(key if kind == "head" else f"{SHORT[key]} (n = {int(rsf.loc[key, 'runs'])})")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    for t, (kind, _, _) in zip(ax.get_yticklabels(), R):
        if kind == "head":
            t.set_fontweight("semibold")
            t.set_color(W.TEXT)
        else:
            t.set_color(W.TEXT2)
    ax.set_ylim(min(ys) - 0.6, 0.45)

    # legend: one entry per environment; the family colours are named in the row labels
    h = [Line2D([], [], color=W.TEXT2, lw=W.px(2.2), alpha=0.5, marker="o", markersize=W.px(8.5),
                markerfacecolor=W.TEXT2, markeredgecolor=W.PAPER, label="Real robot: median of runs; line = range of runs (colour = family)")]
    for s in ("identified", "reallike", "mujoco"):
        st = SIM_STYLE[s]
        h.append(Line2D([], [], ls="none", marker=st["marker"], markersize=W.px(st["size"]) * 1.25,
                        markerfacecolor=st["face"], markeredgecolor=st["edge"], markeredgewidth=W.px(1.6),
                        label=st["label"]))
    fig.legend(handles=h, loc="outside upper center", ncol=2, frameon=False, columnspacing=1.6, handletextpad=0.5)
    W.save(fig, "s2r-predictions")


def delay():
    pid = csv("plant_id").set_index("source")
    order = [  # (source, label, robot?)
        ("sim_mujoco", "MuJoCo", False),
        ("sim_delay50", "50 ms tuning model", False),
        ("gazebo", "Gazebo ({n} runs)", False),
        ("sim_reallike", "Real-like model", False),
        ("real_flat", "Robot, flat ({n} runs)", True),
        ("real_unsaturated", "Robot, unsaturated ({n})", True),
        ("real_uneven", "Robot, uneven ({n} runs)", True),
    ]
    fig, ax = W.new_fig(560, 330)
    n = len(order)
    for i, (src, lab, robot) in enumerate(order):
        y = n - 1 - i
        r = pid.loc[src]
        med, q1, q3 = r.turn_delay_plus_lag_ms, r.turn_delay_plus_lag_q1_ms, r.turn_delay_plus_lag_q3_ms
        d, g = r.turn_delay_ms, r.turn_lag_ms
        shape = "pure delay" if g == 0 else "lag only" if d == 0 else "mostly lag" if g > d else f"{d:.0f} delay + lag"
        col = W.TEXT if robot else W.REF
        ax.plot([q1, q3], [y, y], color=col, lw=W.px(2.2), alpha=0.55 if robot else 0.8, solid_capstyle="round", zorder=2)
        ax.scatter([med], [y], s=W.px(9) ** 2 * 1.9, marker="o", facecolor=col, edgecolor=W.PAPER,
                   linewidths=W.px(2), zorder=3)
        ax.annotate(f"{med:.0f} ms, {shape}", (max(q3, med), y), xytext=(W.px(9), 0), textcoords="offset points",
                    va="center", ha="left", fontsize=W.px(W.FS["note"]), color=W.TEXT if robot else W.TEXT2)
    ax.set_yticks(range(n))
    labs = [lab.format(n=int(pid.loc[src, "turn_fits"])) for src, lab, _ in order]
    ax.set_yticklabels(labs[::-1])
    for t, (_, _, robot) in zip(ax.get_yticklabels(), order[::-1]):
        t.set_color(W.TEXT if robot else W.TEXT2)
    ax.set_xlim(0, 390)
    ax.set_xticks([0, 100, 200])
    ax.set_ylim(-0.6, n - 0.4)
    ax.grid(False)
    ax.grid(True, axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Command → odometry heading (ms)", loc="left")
    ax.spines["bottom"].set_bounds(0, 250)
    W.save(fig, "s2r-delay")


if __name__ == "__main__":
    predictions()
    delay()
