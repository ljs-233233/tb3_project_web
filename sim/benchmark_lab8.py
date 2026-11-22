"""Lab 8 controller on the four shared trajectories, in simulation.

For each trajectory in trajectories/ (eight, star, sine, spiral) it runs your
Lab 8 point-offset controller (class code: the point l ahead of the robot
follows the path, v clipped at 0.22 m/s, w at 2.0 rad/s) and measures how far
that point is from the reference:

  1. defaults    k1 = k2 = 1.0, l = 0.10 (turtlebot_control.py), on the MuJoCo Burger
  2. ideal model same, on the ideal unicycle of the handout (no motors, no
                 wheel slip): the gap to (1) is what the physics costs
  3. best k      the gain k (k1 = k2, l kept at 0.10) with the smallest average
                 error, tried in parallel on the GPU

Run:  cd ~/tb3_project/sim && source ../.venv-sim/bin/activate && python benchmark_lab8.py
Out:  ~/tb3_project/runs/benchmark_lab8/{summary.md, results.json, paths.png}   (~2 min)
"""
import json
import time
from functools import partial
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from tb3sim.controllers import lab8_point_offset
from tb3sim.sim import DT_CTRL, MjxBurger, Unicycle, make_rollout, metrics
from tb3sim.trajectories import SHARED, load

L_OFFSET = 0.10                      # class default; kept fixed so every run scores the same point
K_DEFAULT = 1.0
K_GRID = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
W_MAX = 2.0                          # MAX_ANGULAR in turtlebot_control.py
SETTLE = 3.0                         # seconds simulated after the reference ends
OUT = Path.home() / "tb3_project" / "runs" / "benchmark_lab8"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------ trajectories
names = list(SHARED)
raw = [load(n).astype(np.float32) for n in names]
lens = np.array([len(r) for r in raw])
T = lens.max() + int(SETTLE / DT_CTRL)
refs = np.zeros((len(raw), T, 6), np.float32)
for i, r in enumerate(raw):                   # pad: hold the last point, zero velocity
    refs[i, :len(r)] = r
    refs[i, len(r):, :2] = r[-1, :2]
    refs[i, len(r):, 4] = r[-1, 4]

controller = partial(lab8_point_offset, shift_ref=False, w_max=W_MAX)


def run(sim, ks):
    """Every trajectory x every k in one parallel batch. Returns metrics [len(ks), n_traj]."""
    K, N = len(ks), len(names)
    params = jnp.array([[k, k, L_OFFSET] for k in ks for _ in range(N)], jnp.float32)
    r = jnp.asarray(np.tile(refs, (K, 1, 1)))
    ln = jnp.asarray(np.tile(lens, K))
    init = jnp.tile(jnp.array([[-L_OFFSET, 0.0, 0.0]], jnp.float32), (K * N, 1))  # offset point starts on the path
    poses, cmds = make_rollout(sim, controller)(r, params, init)
    m = metrics(r, ln, poses, cmds, eval_offset=jnp.full(K * N, L_OFFSET), w_max=W_MAX)
    return {k: np.asarray(v).reshape(K, N) for k, v in m.items()}, np.asarray(poses).reshape(K, N, T, 3)


t0 = time.time()
mjx_sim = MjxBurger()
m_sweep, p_sweep = run(mjx_sim, K_GRID)                     # includes k = 1.0 (the default)
print(f"MuJoCo: {len(K_GRID)} gains x {len(names)} trajectories done ({time.time() - t0:.0f} s)", flush=True)
m_ideal, _ = run(Unicycle(), [K_DEFAULT])
i_def = K_GRID.index(K_DEFAULT)
i_best = int(np.argmin(m_sweep["rms_err"].mean(1)))         # smallest average RMS over the 4 trajectories


def table(m, i):
    rows = []
    for j, n in enumerate(names):
        rows.append(dict(trajectory=n, duration_s=float(lens[j] * DT_CTRL),
                         rms_cm=float(m["rms_err"][i, j] * 100), max_cm=float(m["max_err"][i, j] * 100),
                         final_cm=float(m["final_err"][i, j] * 100),
                         contour_cm=float(m["contour_rms"][i, j] * 100),
                         saturated_pct=float(m["sat_frac"][i, j] * 100)))
    return rows


results = {
    "defaults (k=1.0, MuJoCo)": table(m_sweep, i_def),
    "defaults (k=1.0, ideal model)": table(m_ideal, 0),
    f"best k={K_GRID[i_best]} (MuJoCo)": table(m_sweep, i_best),
}
sweep = {f"k={k}": float(m_sweep["rms_err"][i].mean() * 100) for i, k in enumerate(K_GRID)}
json.dump(dict(l=L_OFFSET, w_max=W_MAX, results=results, mean_rms_cm_by_k=sweep),
          open(OUT / "results.json", "w"), indent=1)

lines = ["# Lab 8 controller on the shared trajectories (simulation)", "",
         f"Error of the point l = {L_OFFSET} m ahead of the robot vs the reference, in cm. "
         f"v clipped at 0.22 m/s, w at {W_MAX} rad/s. Run time {time.time() - t0:.0f} s.", ""]
for title, rows in results.items():
    lines += [f"## {title}", "",
              "| trajectory | duration s | RMS err | max err | final err | shape (contour) err | at v/w limit % |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['trajectory']} | {r['duration_s']:.1f} | {r['rms_cm']:.2f} | {r['max_cm']:.2f} | "
              f"{r['final_cm']:.2f} | {r['contour_cm']:.2f} | {r['saturated_pct']:.1f} |" for r in rows]
    lines.append("")
lines += ["## Average RMS error over the 4 trajectories, by gain k (MuJoCo)", "",
          "| k | " + " | ".join(str(k) for k in K_GRID) + " |",
          "|---|" + "---|" * len(K_GRID),
          "| RMS cm | " + " | ".join(f"{v:.2f}" for v in sweep.values()) + " |", ""]
(OUT / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))

# ------------------------------------------------------------------ plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.6))
for j, (ax, n) in enumerate(zip(axes, names)):
    L = lens[j]
    pose = p_sweep[i_def, j, :L]
    point = pose[:, :2] + L_OFFSET * np.stack([np.cos(pose[:, 2]), np.sin(pose[:, 2])], 1)
    ax.plot(refs[j, :L, 0], refs[j, :L, 1], "k--", lw=1.2, label="reference")
    ax.plot(point[:, 0], point[:, 1], "C0", lw=1.4, label=f"point {L_OFFSET} m ahead")
    ax.plot(pose[:, 0], pose[:, 1], "C1", lw=1.0, alpha=0.8, label="robot center")
    ax.set_title(f"{n}: RMS {m_sweep['rms_err'][i_def, j] * 100:.2f} cm")
    ax.set_aspect("equal", "datalim"); ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
fig.suptitle("Lab 8 defaults (k=1, l=0.10) on the MuJoCo Burger")
fig.tight_layout()
fig.savefig(OUT / "paths.png", dpi=100)
print("saved", OUT)
