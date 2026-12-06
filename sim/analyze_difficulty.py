"""What makes a trajectory hard for the TurtleBot? The four shared trajectories, analyzed.

1. Features of each reference (what it asks of the robot): speed, turn rate, curvature,
   how fast these change (acceleration, jerk, angular acceleration), wheel-speed headroom.
2. Errors of every controller along each trajectory (MuJoCo), and which feature
   predicts where the error happens (correlation over all time steps).
3. Difficulty ranking of the four.

Run:  cd ~/tb3_project/sim && source ../.venv-sim/bin/activate && python analyze_difficulty.py
Out:  results/difficulty.md, results/difficulty.png
"""
import numpy as np

from tb3sim.rl import P
from tb3sim.runners import LABEL, Batch, policy_path, run
from tb3sim.sim import DelayedUnicycle, MjxBurger, Unicycle
from tb3sim.trajectories import HALF_TRACK, ROOT, SHARED, WHEEL_RIM_MAX, load

DT = P.DT
names = list(SHARED)
trajs = [load(n) for n in names]
batch = Batch(trajs)
CTRLS = [c for c in ("lab8", "pp", "rl", "rl_lab8", "rl_pp") if c in ("lab8", "pp") or policy_path(c).exists()]


# ------------------------------------------------------------ 1. features
def features(r):
    """Per-step demand signals of a reference table [L, 6] (point reference)."""
    vel = r[:, 2:4]
    speed = np.linalg.norm(vel, axis=1)
    acc = np.gradient(vel, DT, axis=0)
    jerk = np.gradient(acc, DT, axis=0)
    w = r[:, 5]
    alpha = np.gradient(w, DT)
    moving = speed > 0.02
    kappa = np.where(moving, np.abs(w) / np.maximum(speed, 1e-6), 0.0)
    wheel = (speed + HALF_TRACK * np.abs(w)) / WHEEL_RIM_MAX
    return dict(speed=speed, accel=np.linalg.norm(acc, axis=1), jerk=np.linalg.norm(jerk, axis=1),
                turn_rate=np.abs(w), ang_accel=np.abs(alpha), curvature=kappa, wheel=wheel)


F = [features(r) for r in trajs]
summary = []
for n, r, f in zip(names, trajs, F):
    k = f["curvature"][f["speed"] > 0.02]
    sign = np.sign(r[:, 5][np.abs(r[:, 5]) > 0.05])
    summary.append(dict(
        name=n, duration=len(r) * DT, length=float(np.sum(np.linalg.norm(np.diff(r[:, :2], axis=0), axis=1))),
        mean_speed=f["speed"].mean(), max_turn=f["turn_rate"].max(), min_radius=1 / k.max(),
        rms_accel=np.sqrt(np.mean(f["accel"] ** 2)), max_accel=f["accel"].max(),
        rms_jerk=np.sqrt(np.mean(f["jerk"] ** 2)), max_jerk=f["jerk"].max(),
        max_ang_accel=f["ang_accel"].max(), rms_ang_accel=np.sqrt(np.mean(f["ang_accel"] ** 2)),
        wheel_hi=100 * np.mean(f["wheel"] > 0.8), bends=int(np.sum(sign[1:] != sign[:-1]))))

# ------------------------------------------------------ 2. errors along the path
sims = {"MuJoCo": MjxBurger(), "ideal": Unicycle(), "delay 100 ms": DelayedUnicycle(delay=2, lag=0.025)}
err, rms = {}, {}
for sname, sim in sims.items():
    for c in CTRLS:
        m, poses = run(sim, c, batch)
        rms[(sname, c)] = m["rms_err"][0]
        for j, L in enumerate(batch.lens):
            pose = poses[0, j, :L]
            pt = pose[:, :2] + P.L_POINT * np.stack([np.cos(pose[:, 2]), np.sin(pose[:, 2])], 1)
            err[(sname, c, j)] = np.linalg.norm(pt - batch.refs[j, :L, :2], axis=1)
    print(f"{sname} done", flush=True)

FEATS = ["speed", "accel", "jerk", "turn_rate", "ang_accel", "curvature", "wheel"]


def corr(sname, c):
    """Correlation over all time steps of all four trajectories between the error and each feature.
    The error lags the demand, so each feature is smoothed over the preceding 0.5 s."""
    out = {}
    e = np.concatenate([err[(sname, c, j)] for j in range(len(names))])
    for feat in FEATS:
        x = np.concatenate([np.convolve(F[j][feat], np.ones(10) / 10, mode="full")[:len(F[j][feat])]
                            for j in range(len(names))])
        out[feat] = np.corrcoef(x, e)[0, 1]
    return out


C = {(s, c): corr(s, c) for s in sims for c in CTRLS}

# ------------------------------------------------------------------- report
L = ["# What makes a trajectory hard? The four shared trajectories", "",
     "Made by `sim/analyze_difficulty.py`. Errors: the point 0.10 m ahead of the robot vs the reference (cm).", "",
     "## 1. What each trajectory asks of the robot", "",
     "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
rows = [("duration (s)", "duration", "{:.0f}"), ("path length (m)", "length", "{:.1f}"),
        ("mean speed (m/s)", "mean_speed", "{:.3f}"), ("tightest turn radius (m)", "min_radius", "{:.3f}"),
        ("max turn rate (rad/s)", "max_turn", "{:.2f}"),
        ("RMS acceleration (m/s²)", "rms_accel", "{:.3f}"), ("max acceleration (m/s²)", "max_accel", "{:.3f}"),
        ("RMS jerk (m/s³)", "rms_jerk", "{:.2f}"), ("max jerk (m/s³)", "max_jerk", "{:.2f}"),
        ("RMS angular accel (rad/s²)", "rms_ang_accel", "{:.2f}"), ("max angular accel (rad/s²)", "max_ang_accel", "{:.1f}"),
        ("time with wheels > 80% of limit", "wheel_hi", "{:.0f}%"), ("bends (turn direction changes)", "bends", "{}")]
for label, key, fmt in rows:
    L.append(f"| {label} | " + " | ".join(fmt.format(s[key]) for s in summary) + " |")
L += ["", "## 2. RMS error of each controller", ""]
for sname in sims:
    L += [f"**{sname}**", "", "| controller | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    L += [f"| {LABEL[c]} | " + " | ".join(f"{100 * x:.2f}" for x in rms[(sname, c)]) + " |" for c in CTRLS]
    L.append("")
L += ["## 3. What predicts the error? Correlation (over every time step) between the error and each demand", "",
      "Each demand is averaged over the preceding 0.5 s (the error builds up after the demand). "
      "1 = the error rises exactly with it, 0 = unrelated. These are weak (|r| < 0.6): no single demand "
      "explains the error step by step. `difficulty.png` shows why: the error is a steady offset while "
      "cruising plus short spikes right after sudden changes in demand (start, stop, the star's corners).", "",
      "| controller | simulator | " + " | ".join(FEATS) + " |", "|---|---|" + "---|" * len(FEATS)]
for (s, c), d in C.items():
    best = max(d, key=lambda k: d[k])
    L.append(f"| {LABEL[c]} | {s} | " + " | ".join((f"**{d[f]:.2f}**" if f == best else f"{d[f]:.2f}") for f in FEATS) + " |")
# ranking: average over controllers of error relative to that controller's mean over the 4 trajectories
rel = np.mean([rms[("MuJoCo", c)] / rms[("MuJoCo", c)].mean() for c in CTRLS], axis=0)
order = np.argsort(-rel)
L += ["", "## 4. Ranking (MuJoCo, hardest first)", "",
      "Score = each controller's error on the trajectory divided by its average over the four, averaged over controllers.", "",
      "| rank | trajectory | score |", "|---|---|---|"]
L += [f"| {i + 1} | {names[j]} | {rel[j]:.2f} |" for i, j in enumerate(order)]
(ROOT / "results" / "difficulty.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

# --------------------------------------------------------------------- plot
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axes = plt.subplots(3, len(names), figsize=(5 * len(names), 13))
for j, n in enumerate(names):
    Lj = batch.lens[j]
    ref = batch.refs[j, :Lj]
    t = np.arange(Lj) * DT
    ax = axes[0, j]
    sc = ax.scatter(ref[:, 0], ref[:, 1], c=100 * err[("MuJoCo", "lab8", j)], s=4, cmap="inferno_r", vmin=0, vmax=1.5)
    ax.set_title(f"{n}: Lab 8 error (MuJoCo)")
    ax.set_aspect("equal", "datalim"); ax.grid(alpha=0.3)
    ax = axes[1, j]
    for c in CTRLS:
        ax.plot(t, 100 * err[("MuJoCo", c, j)], lw=1, label=LABEL[c])
    ax.set_ylabel("error (cm)"); ax.set_yscale("log"); ax.set_ylim(1e-3, 20); ax.grid(alpha=0.3)
    ax.set_title(f"{n}: error over time (MuJoCo)")
    ax = axes[2, j]
    ax.plot(t, F[j]["accel"], "k", lw=1, label="acceleration (m/s²)")
    ax.plot(t, F[j]["jerk"] / 10, "C3", lw=1, label="jerk / 10 (m/s³)")
    ax.plot(t, F[j]["turn_rate"] / 10, "C0", lw=1, label="turn rate / 10 (rad/s)")
    ax.set_xlabel("time (s)"); ax.grid(alpha=0.3)
    ax.set_title(f"{n}: what the reference demands")
axes[1, 0].legend(fontsize=7)
axes[2, 0].legend(fontsize=7)
fig.colorbar(sc, ax=axes[0, :], shrink=0.8, label="Lab 8 error (cm)")
fig.savefig(ROOT / "results" / "difficulty.png", dpi=80, bbox_inches="tight")
print("saved results/difficulty.md, results/difficulty.png")
