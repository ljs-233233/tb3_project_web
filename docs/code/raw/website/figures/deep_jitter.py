"""Jitter deep dive: two figures.

jitter-traces.png  what the jitter is: the turn-rate command of four real runs on the slow spiral (flat
                   floor, first run of each controller on that path), 12 s window, next to the turn rate the
                   path needs. Left: smooth controllers; right: the same base controller with high gain or a
                   fresh-pose RL residual.
jitter-delay.png   what causes it: each controller's real jitter next to the model identified from the robot
                   logs (150 ms delay), the same model with a 50 ms delay and with no delay.

Data: the team's run logs (runs/slower_real/*.csv) and docs/data/runs.csv, jitter.csv, ablation.csv.
Run from website/figures:  ../../.venv-sim/bin/python -B deep_jitter.py
"""
import numpy as np
from matplotlib.lines import Line2D

from deep_common import CHATTER, SHORT, SMOOTH, W, check_groups, csv, meta, run_log

T0, T1 = 15.0, 27.0
PANELS = [  # (row, col, run id, controller key, title)
    (0, 0, "spiral_slow_lab8_20261208-151329", "lab8", "Lab 8, gains k = 1"),
    (0, 1, "spiral_slow_lab8_tuned_20261208-135315", "lab8_tuned", "Lab 8, Optuna-tuned gains (k ≈ 8.4–8.6)"),
    (1, 0, "spiral_slow_rl_lab8_v4_20261208-135843", "rl_lab8_smo", "rl_lab8_smo, trained on late poses"),
    (1, 1, "spiral_slow_rl_lab8_v3_20261208-135458", "rl_lab8_op", "rl_lab8_op, trained on fresh poses"),
]


def stalls(df):
    """(start t, end t, ticks) of runs of identical logged poses (odometry gave no new pose)."""
    same = (df.x.diff() == 0) & (df.y.diff() == 0) & (df.theta.diff() == 0)
    out, i, n = [], 0, len(df)
    s = same.to_numpy()
    while i < n:
        if s[i]:
            j = i
            while j + 1 < n and s[j + 1]:
                j += 1
            out.append((df.t.iloc[i - 1], df.t.iloc[j], j - i + 2))
            i = j + 1
        else:
            i += 1
    return out


def traces():
    runs = csv("runs").set_index("run_id")
    fig, axs = W.new_fig(1040, 470, 2, 2, sharex=True, sharey=True)
    for r, c, rid, key, title in PANELS:
        ax = axs[r, c]
        m = meta(key)
        df = run_log("slower_real", rid)
        w = df[(df.t >= T0) & (df.t <= T1)]
        ax.plot(w.t, w.thetadot_d, color=W.REF, lw=W.px(5), alpha=0.6, solid_capstyle="butt", zorder=1)
        ax.plot(w.t, w.w_cmd, color=m["color"], lw=W.px(2), zorder=2)
        row = runs.loc[rid]
        ax.set_title(f"{title}", loc="left", fontsize=W.px(W.FS["label"]), pad=W.px(20))
        ax.text(0, 1.02, f"this run: {row.rms_cm:.2f} cm RMS · jitter {row.jitter_rad_s_per_step:.3f} rad/s per step"
                f" · {row.turn_reversals_per_s:.1f} turn reversals per s", transform=ax.transAxes,
                fontsize=W.px(W.FS["note"]), color=W.TEXT2, va="bottom")
        ax.set_ylim(-1.75, 2.25)
        ax.set_yticks([-1, 0, 1, 2])
        ax.grid(False)
        ax.grid(True, axis="y")
        if key == "lab8":   # point at the longest odometry stall in the window
            st = max((s for s in stalls(w) if s[0] >= T0), key=lambda s: s[2])
            t_mid = (st[0] + st[1]) / 2
            i = int(np.argmin(np.abs(w.t.to_numpy() - st[1])))
            print(f"Lab 8 panel: pose identical for {st[2]} logged ticks, {st[0]:.2f}-{st[1]:.2f} s")
            ax.annotate(f"odometry gave no new pose for {st[2]} ticks:\nthe command ramps, then snaps back",
                        xy=(st[1], w.w_cmd.iloc[i]), xytext=(t_mid + 1.2, 1.45), fontsize=W.px(W.FS["note"]),
                        color=W.TEXT2, va="center",
                        arrowprops=dict(arrowstyle="-", color=W.TEXT2, lw=W.px(1), shrinkA=2, shrinkB=3))
    for ax in axs[1]:
        ax.set_xlabel("Time in the run (s)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Turn rate (rad/s)")
    h = [Line2D([], [], color=W.REF, lw=W.px(5), alpha=0.6, label="turn rate the path needs (reference)"),
         Line2D([], [], color=meta("lab8")["color"], lw=W.px(2), label="turn command, Lab 8 (top row)"),
         Line2D([], [], color=meta("rl_lab8_smo")["color"], lw=W.px(2), label="turn command, RL + Lab 8 (bottom row)")]
    fig.legend(handles=h, loc="outside upper center", ncol=3, frameon=False)
    W.save(fig, "jitter-traces")


SIMS = [("identified", "Identified model, 150 ms delay (fitted to the robot logs)", "D", W.TEXT, W.TEXT, 6.5),
        ("delay_1", "Same model with a 50 ms delay", "s", W.REF, W.REF, 6.5),
        ("no_delay", "Same model with no delay", "o", "none", W.TEXT2, 7)]
SUB = {"real": 0.27, "identified": 0.09, "delay_1": -0.09, "no_delay": -0.27}


def delay_ablation():
    jit = csv("jitter")
    check_groups(jit)
    jf = jit[jit.floor == "flat"].set_index("controller_key")
    ab = csv("ablation").pivot_table(index="controller_key", columns="variant", values="jitter_rad_s_per_step")
    rows, y = [], 0.0
    for head, keys in (("Smooth on the robot", SMOOTH), ("Chatters on the robot", CHATTER)):
        rows.append(("head", head, y)); y -= 0.85
        for k in keys:
            rows.append(("ctrl", k, y)); y -= 1.0
        y -= 0.15
    fig, ax = W.new_fig(1000, 500)
    ax.set_xscale("log")
    ax.set_xlim(0.006, 0.42)
    ticks = [0.01, 0.02, 0.05, 0.1, 0.2]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.grid(False)
    ax.grid(True, axis="x")
    for kind, key, y in rows:
        if kind != "ctrl":
            continue
        m = meta(key)
        med, lo, hi = jf.loc[key, ["jitter_median", "jitter_min", "jitter_max"]].astype(float)
        yr = y + SUB["real"]
        ax.plot([lo, hi], [yr, yr], color=m["color"], lw=W.px(2.2), alpha=0.5, solid_capstyle="round", zorder=2)
        W.mark(ax, [med], [yr], m, size_px=8.5)
        for v, _, mk, face, edge, size in SIMS:
            ax.scatter([float(ab.loc[key, v])], [y + SUB[v]], s=W.px(size) ** 2 * 1.9, marker=mk, facecolor=face,
                       edgecolor=edge, linewidths=W.px(1.6), zorder=4)
    ys = [y for _, _, y in rows]
    ax.set_yticks(ys)
    ax.set_yticklabels([k if kind == "head" else f"{SHORT[k]} (n = {int(jf.loc[k, 'runs'])})" for kind, k, _ in rows])
    for t, (kind, _, _) in zip(ax.get_yticklabels(), rows):
        t.set_fontweight("semibold" if kind == "head" else "normal")
        t.set_color(W.TEXT if kind == "head" else W.TEXT2)
    yb = [y for kind, _, y in rows if kind == "head"][1] + 0.55
    ax.axhline(yb, color=W.AXIS, lw=W.px(1), zorder=1)
    ax.set_ylim(min(ys) - 0.6, 0.45)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Turn-command jitter (rad/s per 50 ms step, log scale)")
    h = [Line2D([], [], color=W.TEXT2, lw=W.px(2.2), alpha=0.5, marker="o", markersize=W.px(8.5),
                markerfacecolor=W.TEXT2, markeredgecolor=W.PAPER,
                label="Real robot, slow paths, flat floor: median of runs; line = range (colour = family)")]
    for _, lab, mk, face, edge, size in SIMS:
        h.append(Line2D([], [], ls="none", marker=mk, markersize=W.px(size) * 1.25, markerfacecolor=face,
                        markeredgecolor=edge, markeredgewidth=W.px(1.6), label=lab))
    fig.legend(handles=h, loc="outside upper center", ncol=2, frameon=False, columnspacing=1.6)
    W.save(fig, "jitter-delay")


if __name__ == "__main__":
    traces()
    delay_ablation()
