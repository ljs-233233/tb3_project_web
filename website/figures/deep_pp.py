"""Lab 8 vs pure pursuit deep dive: two figures.

pp-star-tip.png         one tip of the half-size star, simulated on the ideal unicycle with the ROS node's own
                        controller code (Lab 8 k = 1; pure pursuit tau 0.4 s, kv 4 /s, 5 cm lookahead floor):
                        speed and turn commands and the tracked point's error. Computed for this site; the same
                        model and code as website/analysis/16_pp_mechanism.py (checked against
                        docs/data/lab8_vs_pp_ideal.csv below).
pp-real-divergence.png  the real pure-pursuit run on the slow spiral that diverged: the faster wheel's
                        commanded speed against the robot's top wheel speed, and the error (odometry), next to
                        the second pure-pursuit run on the same path.

Run from website/figures:  ../../.venv-sim/bin/python -B deep_pp.py
"""
import math
import sys

sys.dont_write_bytecode = True          # importing our package must not write __pycache__

import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from deep_common import ROOT, W, csv, fmt_cm, meta, run_log  # noqa: E402

sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "tb3_tracking"))
from tb3_tracking import pure_pursuit as PPC  # noqa: E402
from tb3_tracking.controllers import lab8_point_offset  # noqa: E402

DT, L, HT, WR = 0.05, 0.10, 0.08, 0.033      # control period, tracked point, half track, wheel radius
WHEEL_MAX = 6.9                              # rad/s: the simulator's wheel cap (0.228 m/s)
REAL_TOP = 0.19                              # m/s: the real wheels' top speed (sim/tune_classical.py:64)


def simulate(ref, ctrl, settle=3.0):
    """Ideal unicycle (sim/tb3sim/sim.py Unicycle: wheel clip, midpoint heading), start with the tracked point on the
    path, heading +x. Returns poses, commands, tracked-point error, centre reference and PP's 'behind' distance."""
    Lr = len(ref)
    T = Lr + int(round(settle / DT))
    R = np.zeros((T, 6)); R[:Lr] = ref; R[Lr:, :2] = ref[-1, :2]; R[Lr:, 4] = ref[-1, 4]
    Cc = PPC.center_reference(R, L, DT, np.array(Lr))
    st = np.array([-L, 0.0, 0.0])
    poses, cmds, behind = np.zeros((T, 3)), np.zeros((T, 2)), np.full(T, np.nan)
    ntau = int(round(PPC.TAU / DT))
    for t in range(T):
        poses[t] = st
        if ctrl == "lab8":
            v, w = lab8_point_offset(tuple(st), R[t], 1.0, 1.0, L, w_max=2.0)
        else:
            c_now, c_ah = Cc[t], Cc[min(t + ntau, T - 1)]
            v, w = PPC.pure_pursuit(st, c_now, c_ah, PPC.KV, w_max=2.0, ld_min=PPC.LD_MIN)
            behind[t] = math.cos(st[2]) * (c_now[0] - st[0]) + math.sin(st[2]) * (c_now[1] - st[1])
        cmds[t] = v, w
        wl, wr = np.clip([(v - w * HT) / WR, (v + w * HT) / WR], -WHEEL_MAX, WHEEL_MAX)
        va, wa = WR * (wl + wr) / 2, WR * (wr - wl) / (2 * HT)
        thm = st[2] + 0.5 * wa * DT
        st = st + DT * np.array([va * math.cos(thm), va * math.sin(thm), wa])
    pt = poses[:, :2] + L * np.column_stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])])
    e = pt[:Lr] - R[:Lr, :2]
    vc = Cc[:, 2] * np.cos(Cc[:, 4]) + Cc[:, 3] * np.sin(Cc[:, 4])
    return dict(cmds=cmds, e=e, err=np.hypot(*e.T), vc=vc, behind=behind, R=R, Lr=Lr)


def star_tip():
    ref = np.load(ROOT / "trajectories" / "star.npz")["ref"].astype(float)
    pp, lab = simulate(ref, "pp"), simulate(ref, "lab8")
    # same numbers as the ideal-unicycle analysis (docs/data/lab8_vs_pp_ideal.csv)
    ideal = csv("lab8_vs_pp_ideal").set_index(["path", "controller_key"])
    for s, k in ((pp, "pp"), (lab, "lab8")):
        rms = 100 * math.sqrt(np.mean(s["err"] ** 2))
        assert abs(rms - ideal.loc[("star", k), "rms_cm"]) < 2e-3, (k, rms)
        assert abs(100 * s["err"].max() - ideal.loc[("star", k), "max_cm"]) < 2e-3, k
    t = np.arange(len(pp["cmds"])) * DT
    a, b = int(22.0 / DT), int(32.5 / DT) + 1
    sl = slice(a, b)
    tt = t[sl]
    # along-track component of PP's error (negative = behind schedule), in the reference's direction of motion
    Lr = pp["Lr"]
    vxy = ref[:, 2:4]
    sp = np.hypot(*vxy.T)
    th = np.where(sp > 1e-3, np.arctan2(vxy[:, 1], vxy[:, 0]), ref[:, 4])
    along = pp["e"][:, 0] * np.cos(th) + pp["e"][:, 1] * np.sin(th)
    cpp, clab = meta("pp")["color"], meta("lab8")["color"]

    fig, axs = W.new_fig(1000, 540, 3, 1, sharex=True)
    rev = pp["vc"][sl] < 0
    i0, i1 = np.argmax(rev), len(rev) - np.argmax(rev[::-1]) - 1
    for ax in axs:
        ax.axvspan(tt[i0], tt[i1], color=W.PAPER2, zorder=0, lw=0)
        ax.grid(False)
        ax.grid(True, axis="y")
    # speed
    ax = axs[0]
    ax.plot(tt, pp["vc"][sl], color=W.REF, lw=W.px(6), alpha=0.55, solid_capstyle="butt", zorder=1)
    ax.plot(tt, lab["cmds"][sl, 0], color=clab, lw=W.px(2), zorder=3)
    ax.plot(tt, pp["cmds"][sl, 0], color=cpp, lw=W.px(2), zorder=3)
    ax.axhline(0.22, color=W.TEXT2, lw=W.px(1), ls=(0, (4, 3)), zorder=2)
    ax.set_ylabel("Speed (m/s)")
    ax.set_ylim(-0.19, 0.27)
    ax.set_yticks([-0.1, 0, 0.1, 0.2])
    cap = (pp["cmds"][:, 0] >= 0.2199) & (t > 27.5) & (t < 32)
    ref_speed = float(np.max(sp))
    head = 0.22 - ref_speed
    tc = t[cap]
    ax.annotate(f"pure pursuit at its 0.22 m/s limit:\nonly {head:.3f} m/s faster than the reference",
                xy=(tc.mean(), 0.22), xytext=(28.35, 0.045), fontsize=W.px(W.FS["note"]), color=W.TEXT2,
                ha="left", va="center", arrowprops=dict(arrowstyle="-", color=W.TEXT2, lw=W.px(1), shrinkA=1, shrinkB=2))
    ax.text(tt[i0] + 0.07, 0.135, "the centre must back up", fontsize=W.px(W.FS["note"]), color=W.TEXT2)
    # turn rate
    ax = axs[1]
    ax.plot(tt, lab["cmds"][sl, 1], color=clab, lw=W.px(2), zorder=3)
    ax.plot(tt, pp["cmds"][sl, 1], color=cpp, lw=W.px(2), zorder=3)
    for y in (-2, 2):
        ax.axhline(y, color=W.TEXT2, lw=W.px(1), ls=(0, (4, 3)), zorder=2)
    ax.set_ylabel("Turn rate (rad/s)")
    ax.set_ylim(-2.4, 2.4)
    ax.set_yticks([-2, -1, 0, 1, 2])
    v_pp = pp["cmds"][:, 0]
    k = next(i for i in range(int(26.3 / DT), int(27.3 / DT)) if v_pp[i] < 0 <= v_pp[i + 1])   # PP's v crosses 0
    k = k - 1                                  # the tick before the crossing: the top of pure pursuit's hump
    ax.annotate("pure pursuit: ω = vκ stays near 0\nwhile its own speed v passes through 0",
                xy=(t[k], pp["cmds"][k, 1]), xytext=(t[k] + 0.8, 1.2), fontsize=W.px(W.FS["note"]), color=W.TEXT2,
                va="center", arrowprops=dict(arrowstyle="-", color=W.TEXT2, lw=W.px(1), shrinkA=1, shrinkB=3))
    ax.annotate(f"Lab 8 turns at {lab['cmds'][k, 1]:.1f} rad/s".replace("-", "\u2212"), xy=(t[k], lab["cmds"][k, 1]),
                xytext=(t[k] - 3.5, -1.55), fontsize=W.px(W.FS["note"]), color=W.TEXT2,
                arrowprops=dict(arrowstyle="-", color=W.TEXT2, lw=W.px(1), shrinkA=1, shrinkB=3))
    # error
    ax = axs[2]
    ax.plot(tt, 100 * lab["err"][sl], color=clab, lw=W.px(2), zorder=3)
    ax.plot(tt, 100 * pp["err"][sl], color=cpp, lw=W.px(2), zorder=3)
    ax.plot(tt, -100 * along[sl], color=cpp, lw=W.px(1.4), ls=(0, (3, 2.5)), zorder=3)
    ax.set_ylabel("Error (cm)")
    ax.set_ylim(-0.6, 13.5)
    ax.set_yticks([0, 4, 8, 12])
    m = a + int(np.argmax(pp["err"][sl]))
    ax.annotate(f"{fmt_cm(100 * pp['err'][m])} cm, on the next leg", xy=(t[m], 100 * pp["err"][m]),
                xytext=(t[m] + 0.6, 12.4), fontsize=W.px(W.FS["note"]), color=W.TEXT2, va="center",
                arrowprops=dict(arrowstyle="-", color=W.TEXT2, lw=W.px(1), shrinkA=1, shrinkB=3))
    ax.text(28.6, 2.0, f"Lab 8: at most {fmt_cm(100 * lab['err'].max())} cm on the whole star",
            fontsize=W.px(W.FS["note"]), color=W.TEXT2)
    ax.set_xlabel("Time on the half-size star (s); ideal unicycle simulation, the ROS node's controller code")
    ax.set_xlim(tt[0], tt[-1])
    h = [Line2D([], [], color=clab, lw=W.px(2), label="Lab 8 (k = 1)"),
         Line2D([], [], color=cpp, lw=W.px(2), label="Pure pursuit (carrot 0.4 s ahead, speed gain 4 /s)"),
         Line2D([], [], color=cpp, lw=W.px(1.4), ls=(0, (3, 2.5)), label="pure pursuit's error along the path (behind schedule)"),
         Line2D([], [], color=W.REF, lw=W.px(6), alpha=0.55, label="speed of the centre reference"),
         Patch(facecolor=W.PAPER2, label="the centre reference drives backwards")]
    fig.legend(handles=h, loc="outside upper center", ncol=3, frameon=False, columnspacing=1.4)
    print(f"star tip: PP max {100 * pp['err'].max():.2f} cm at {t[np.argmax(pp['err'])]:.2f} s, "
          f"Lab 8 max {100 * lab['err'].max():.2f} cm; PP behind max {100 * np.nanmax(pp['behind'][:Lr]):.2f} cm; "
          f"headroom {head:.4f} m/s; PP w at {t[k]:.2f} s = {pp['cmds'][k, 1]:.3f}, Lab 8 {lab['cmds'][k, 1]:.3f}")
    W.save(fig, "pp-star-tip")


def backjumps(df, min_mm=3.0):
    """Ticks where the logged pose moved backwards along the heading by more than min_mm while driving forward."""
    dx, dy = df.x.diff(), df.y.diff()
    along = dx * np.cos(df.theta.shift()) + dy * np.sin(df.theta.shift())
    fwd = df.v_cmd.shift() > 0.02
    return df.index[(along < -min_mm / 1000) & fwd], along


def divergence():
    runs = csv("runs").set_index("run_id")
    rid, other = "spiral_slow_pp_20261208-140017", "spiral_slow_pp_20261208-151132"
    df, d2 = run_log("slower_real", rid), run_log("slower_real", other)
    ref_dur = float(runs.loc[rid, "ref_duration_s"])
    wheel = np.maximum(np.abs(df.v_cmd - HT * df.w_cmd), np.abs(df.v_cmd + HT * df.w_cmd))
    ref_speed = np.hypot(df.xdot_d, df.ydot_d)
    idx, along = backjumps(df)
    j = [i for i in idx if 12.0 < df.t[i] < 13.5]
    assert j, "expected the backward pose jump near 12.65 s"
    j = j[0]
    tj, jump_mm = float(df.t[j]), -1000 * float(along[j])
    print(f"PP divergence: backward pose jump {jump_mm:.1f} mm at {tj:.2f} s; "
          f"v {df.v_cmd[j - 1]:.3f} -> {df.v_cmd[j]:.3f} m/s")
    c = meta("pp")["color"]
    fig, axs = W.new_fig(1000, 470, 2, 1, sharex=True, gridspec_kw=dict(height_ratios=[1, 1]))
    ax = axs[0]
    ax.plot(df.t, ref_speed, color=W.REF, lw=W.px(5), alpha=0.6, solid_capstyle="butt", zorder=1)
    ax.plot(df.t, wheel, color=c, lw=W.px(1.6), zorder=3)
    ax.axhline(REAL_TOP, color=W.TEXT, lw=W.px(1.2), ls=(0, (4, 3)), zorder=2)
    ax.text(17.0, REAL_TOP + 0.012, "≈0.19 m/s: the real wheels' top speed (our measurement)", fontsize=W.px(W.FS["note"]),
            color=W.TEXT2)
    ax.set_ylabel("Speed (m/s)")
    ax.set_ylim(0, 0.37)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.grid(False)
    ax.grid(True, axis="y")
    ax.annotate(f"odometry pose jumps {jump_mm:.1f} mm backwards ({tj:.2f} s);\npure pursuit's speed loop asks for more",
                xy=(tj, wheel[j]), xytext=(tj + 1.6, 0.05), fontsize=W.px(W.FS["note"]), color=W.TEXT2, va="center",
                arrowprops=dict(arrowstyle="-", color=W.TEXT2, lw=W.px(1), shrinkA=1, shrinkB=3))
    ax = axs[1]
    ax.set_yscale("log")
    ax.plot(d2.t, d2.err_cm.clip(lower=0.03), color=W.REF, lw=W.px(1.6), zorder=2)
    ax.plot(df.t, df.err_cm.clip(lower=0.03), color=c, lw=W.px(1.6), zorder=3)
    ax.set_ylim(0.05, 300)
    ax.set_yticks([0.1, 1, 10, 100])
    ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.grid(False)
    ax.grid(True, axis="y")
    ax.set_ylabel("Error (cm, log)")
    ax.axvline(ref_dur, color=W.AXIS, lw=W.px(1), zorder=1)
    ax.text(ref_dur + 0.4, 0.09, "path\nends", ha="left", fontsize=W.px(W.FS["note"]), color=W.TEXT2)
    ax.set_xlabel("Time in the run (s)")
    ok = "reached the goal" if bool(runs.loc[other, "reached_goal"]) else "missed the goal"
    h = [Line2D([], [], color=c, lw=W.px(1.6),
                label=f"Pure pursuit, the run that diverged ({fmt_cm(runs.loc[rid, 'rms_cm'])} cm RMS, missed the goal): "
                      "faster wheel's commanded speed (top), error (bottom)"),
         Line2D([], [], color=W.REF, lw=W.px(1.6),
                label=f"Same controller and path, the repeat run ({fmt_cm(runs.loc[other, 'rms_cm'])} cm RMS, {ok}): error"),
         Line2D([], [], color=W.REF, lw=W.px(5), alpha=0.6, label="speed of the reference point")]
    fig.legend(handles=h, loc="outside upper left", ncol=1, frameon=False)
    W.save(fig, "pp-real-divergence")


if __name__ == "__main__":
    star_tip()
    divergence()
