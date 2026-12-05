"""Every tracking controller on the four shared trajectories, same task, same scoring.

Controllers (all keep the point 0.10 m ahead of the robot on the reference,
v clipped at 0.22 m/s, w at 2.0 rad/s):
    Lab 8                 class point-offset controller, k = 1 (default) and the best k
    pure pursuit          on the matching center path, (tau, kv) = (0.4, 4) and the best pair
    pure RL               policies/rl_pure.npz
    RL residual on Lab 8  policies/rl_lab8.npz          (train_rl.py --base lab8)
    RL residual on PP     policies/rl_pp.npz            (train_rl.py --base pp)
RL policies that have not been trained yet are left out.

Simulators:
    MuJoCo (MJX)          what the RL policies were trained on; gains are tuned here
    ideal unicycle        no motors, no delay
    + delay d, lag 25 ms  ideal unicycle whose commands arrive d control steps (50 ms
                          each) late, with a 25 ms wheel-speed lag: a stand-in for the
                          latency of a ROS loop (stale odometry + cmd_vel transport)

Run:  cd ~/tb3_project/sim && source ../.venv-sim/bin/activate && python benchmark_controllers.py
Out:  results/controllers_compare.{md,png}, runs/benchmark_controllers/results.json   (~5 min on a CPU)
"""
import itertools
import json
import time

import numpy as np

from tb3sim.rl import P
from tb3sim.runners import LABEL, Batch, policy_path, run
from tb3sim.sim import DelayedUnicycle, MjxBurger, Unicycle
from tb3sim.trajectories import ROOT, SHARED, load

K_GRID = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
PP_GRID = list(itertools.product([0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0], [0.5, 1.0, 2.0, 4.0, 8.0]))
OUT = ROOT / "runs" / "benchmark_controllers"
OUT.mkdir(parents=True, exist_ok=True)

names = list(SHARED)
batch = Batch([load(n) for n in names])
t0 = time.time()

# ------------------------------------------------- tune the classical gains in MuJoCo
mjx = MjxBurger()
m_k, _ = run(mjx, "lab8", batch, params=[(k, k, P.L_POINT) for k in K_GRID])
best_k = K_GRID[int(np.argmin(m_k["rms_err"].mean(1)))]
m_pp, _ = run(mjx, "pp", batch, params=PP_GRID)
best_pp = PP_GRID[int(np.argmin(m_pp["rms_err"].mean(1)))]
print(f"tuned in MuJoCo: Lab 8 k = {best_k}, pure pursuit (tau, kv) = {best_pp} ({time.time() - t0:.0f} s)", flush=True)

# (key, label, controller, params)
entries = [("lab8", "Lab 8 (k=1)", "lab8", (1.0, 1.0, P.L_POINT)),
           ("lab8_best", f"Lab 8 (k={best_k:g}, tuned)", "lab8", (best_k, best_k, P.L_POINT)),
           ("pp", f"pure pursuit (tau={P.PP_TAU:g}, kv={P.PP_KV:g})", "pp", (P.PP_TAU, P.PP_KV)),
           ("pp_best", f"pure pursuit (tau={best_pp[0]:g}, kv={best_pp[1]:g}, tuned)", "pp", best_pp)]
for c in ("rl", "rl_lab8", "rl_pp"):
    if policy_path(c).exists():
        entries.append((c, LABEL[c], c, None))
    else:
        print(f"{LABEL[c]}: no {policy_path(c).name}, left out (train it with train_rl.py)")

sims = {"MuJoCo": mjx, "ideal": Unicycle()}
for d in (1, 2, 3):
    sims[f"delay {d * 50} ms"] = DelayedUnicycle(delay=d, lag=0.025)

results, poses_mjx = {}, {}
for key, label, ctrl, params in entries:
    results[key] = {}
    for sname, sim in sims.items():
        m, p = run(sim, ctrl, batch, params=None if params is None else [params])
        results[key][sname] = {k: [float(x) for x in v[0]] for k, v in m.items()}
        if sname == "MuJoCo":
            poses_mjx[key] = p[0]
    print(f"{label}: done ({time.time() - t0:.0f} s)", flush=True)
labels = {key: label for key, label, _, _ in entries}
json.dump(dict(trajectories=names, best_k=best_k, best_pp=best_pp, labels=labels, results=results,
               lab8_k_sweep={str(k): float(v) for k, v in zip(K_GRID, m_k["rms_err"].mean(1) * 100)},
               pp_sweep={f"{t},{kv}": float(v) for (t, kv), v in zip(PP_GRID, m_pp["rms_err"].mean(1) * 100)}),
          open(OUT / "results.json", "w"), indent=1)


# ------------------------------------------------------------------------ report
def cm(x):
    return f"{100 * x:.2f}"


lines = ["# Lab 8 vs pure pursuit vs RL (pure and residual)", "",
         "Error of the point 0.10 m ahead of the robot vs the reference (cm), on the four shared "
         "trajectories. v clipped at 0.22 m/s, w at 2.0 rad/s for every controller. The RL policies "
         "never saw these trajectories. Made by `sim/benchmark_controllers.py`.", "",
         "## MuJoCo (MJX): RMS error per trajectory", "",
         "| controller | " + " | ".join(names) + " | average | max err (worst) | at v/w limit % |",
         "|---|" + "---|" * (len(names) + 3)]
for key in results:
    r = results[key]["MuJoCo"]
    lines.append(f"| {labels[key]} | " + " | ".join(cm(x) for x in r["rms_err"]) +
                 f" | **{cm(np.mean(r['rms_err']))}** | {cm(max(r['max_err']))} | {100 * np.mean(r['sat_frac']):.1f} |")
lines += ["", "## Robustness: average RMS over the 4 trajectories, by simulator", "",
          "Delay = commands applied that many ms late, plus a 25 ms wheel lag (ideal unicycle otherwise). "
          "A ROS loop has some delay that the MuJoCo training model does not.", "",
          "| controller | " + " | ".join(sims) + " |", "|---|" + "---|" * len(sims)]
for key in results:
    lines.append(f"| {labels[key]} | " + " | ".join(cm(np.mean(results[key][s]["rms_err"])) for s in sims) + " |")
lines += ["", "## Star only (sharp corners)", "",
          "| controller | " + " | ".join(sims) + " |", "|---|" + "---|" * len(sims)]
j = names.index("star")
for key in results:
    lines.append(f"| {labels[key]} | " + " | ".join(cm(results[key][s]["rms_err"][j]) for s in sims) + " |")
lines += ["", f"Tuned gains: best of k in {K_GRID} for Lab 8 and of {len(PP_GRID)} (tau, kv) pairs for "
          "pure pursuit, by average RMS in MuJoCo. Run time "
          f"{time.time() - t0:.0f} s.", ""]
(ROOT / "results" / "controllers_compare.md").write_text("\n".join(lines))
print("\n".join(lines))

# -------------------------------------------------------------------------- plot
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

show = [k for k in ("lab8", "pp", "rl", "rl_lab8", "rl_pp") if k in results]
colors = dict(lab8="C0", pp="C2", rl="C3", rl_lab8="C1", rl_pp="C4")
fig, axes = plt.subplots(1, len(names) + 1, figsize=(5 * (len(names) + 1), 4.8))
for j, (ax, n) in enumerate(zip(axes, names)):
    L = batch.lens[j]
    ax.plot(batch.refs[j, :L, 0], batch.refs[j, :L, 1], "k--", lw=1.2, label="reference")
    for key in show:
        pose = poses_mjx[key][j, :L]
        pt = pose[:, :2] + P.L_POINT * np.stack([np.cos(pose[:, 2]), np.sin(pose[:, 2])], 1)
        ax.plot(pt[:, 0], pt[:, 1], colors[key], lw=1.1, label=labels[key])
    ax.set_title(f"{n} (MuJoCo)")
    ax.set_aspect("equal", "datalim"); ax.grid(alpha=0.3)
axes[0].legend(fontsize=7)
ax = axes[-1]
x = np.arange(len(sims))
for i, key in enumerate(show):
    ax.plot(x, [100 * np.mean(results[key][s]["rms_err"]) for s in sims], "o-", color=colors[key], label=labels[key])
ax.set_xticks(x, list(sims), rotation=20, fontsize=8)
ax.set_yscale("log")
ax.set_ylabel("average RMS error (cm, log)")
ax.set_title("robustness to delay")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=7)
fig.suptitle("Point 0.10 m ahead of the robot: Lab 8 vs pure pursuit vs RL")
fig.tight_layout()
fig.savefig(ROOT / "results" / "controllers_compare.png", dpi=100)
print("saved results/controllers_compare.md, results/controllers_compare.png and", OUT / "results.json")
