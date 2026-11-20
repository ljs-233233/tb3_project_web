"""Lab 8 point-offset controller baseline on the MJX Burger.

Every variant is scored on the ROBOT CENTER following the reference (a point
that does not depend on the controller's own parameters; RL is scored the same
way). For the Lab 8 code the error of its own offset point is reported too.

Variants (all clip v at 0.22 m/s and w at 2.0 rad/s, like turtlebot_control.py):
  lab8 code, defaults   shift_ref=False, k1=k2=1.0, l=0.10 (the class code as-is).
                        The path is planned from the offset point, so the robot
                        starts with that point on the path (center l behind).
  lab8 code, tuned      Same, with (k, l) picked by a sweep on a tuning set.
  center-tracking       shift_ref=True: the offset point tracks the reference's
                        offset point, so the robot center follows the path.
                        (k, l) tuned the same way.
  center, kinematic     Same as above on the ideal unicycle (physics gap check).

Run:  cd ~/tb3_project/sim && python benchmark_lab8.py
Out:  ~/tb3_project/runs/benchmark_lab8/{results.json, summary.md, examples.png}
"""
import argparse
import itertools
import json
import time
from functools import partial
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from tb3sim.controllers import lab8_point_offset
from tb3sim.sim import DT_CTRL, MjxBurger, Unicycle, make_rollout, metrics
from tb3sim.trajectories import FAMILIES, make_batch

p = argparse.ArgumentParser()
p.add_argument("--n-test", type=int, default=200, help="test trajectories per family")
p.add_argument("--n-tune", type=int, default=32, help="tuning trajectories per family")
p.add_argument("--t-max", type=float, default=120.0)
p.add_argument("--chunk", type=int, default=2880)
args = p.parse_args()

OUT = Path.home() / "tb3_project" / "runs" / "benchmark_lab8"
OUT.mkdir(parents=True, exist_ok=True)
K_GRID = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
L_GRID = [0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3]
W_MAX = 2.0
METRIC_KEYS = ("rms_err", "max_err", "final_err", "contour_rms", "sat_frac")
_rollouts = {}


def load(n, seed):
    refs, lens, fam = [], [], []
    for i, f in enumerate(FAMILIES):
        r, l = make_batch(f, n, DT_CTRL, args.t_max, seed=seed * 100 + i)
        refs.append(r); lens.append(l); fam += [f] * n
    return np.concatenate(refs), np.concatenate(lens), np.array(fam)


def run(sim, shift, refs, lens, params):
    """params [N,3] = (k1, k2, l). Returns center metrics (plus 'point_rms_err',
    the offset point's RMS error, for the Lab 8 code) and center poses."""
    key = (sim.name, shift)
    if key not in _rollouts:
        _rollouts[key] = make_rollout(sim, partial(lab8_point_offset, shift_ref=shift, w_max=W_MAX))
    roll = _rollouts[key]
    N, C = len(refs), args.chunk
    l = params[:, 2]
    init = np.zeros((N, 3), np.float32)
    if not shift:                       # offset point starts on the path
        init[:, 0] = -l
    pad = (-N) % C                      # pad to whole chunks: one compile per variant
    idx = np.concatenate([np.arange(N), np.zeros(pad, int)])
    out = {k: [] for k in METRIC_KEYS + ("point_rms_err",)}
    poses_all = []
    for s in range(0, len(idx), C):
        j = idx[s:s + C]
        r, ln = jnp.asarray(refs[j]), jnp.asarray(lens[j])
        poses, cmds = roll(r, jnp.asarray(params[j]), jnp.asarray(init[j]))
        m = metrics(r, ln, poses, cmds, w_max=W_MAX)
        for k in METRIC_KEYS:
            out[k].append(np.asarray(m[k]))
        if not shift:
            mp = metrics(r, ln, poses, cmds, eval_offset=jnp.asarray(l[j]), w_max=W_MAX)
            out["point_rms_err"].append(np.asarray(mp["rms_err"]))
        poses_all.append(np.asarray(poses))
    out = {k: np.concatenate(v)[:N] if v else None for k, v in out.items()}
    return out, np.concatenate(poses_all)[:N]


def summarize(m, fam, lens):
    res = {}
    for f in FAMILIES:
        sel = fam == f
        res[f] = {
            "rms_err_cm": float(m["rms_err"][sel].mean() * 100),
            "rms_err_p95_cm": float(np.percentile(m["rms_err"][sel], 95) * 100),
            "max_err_cm": float(m["max_err"][sel].mean() * 100),
            "contour_rms_cm": float(m["contour_rms"][sel].mean() * 100),
            "final_err_cm": float(m["final_err"][sel].mean() * 100),
            "saturated_pct": float(m["sat_frac"][sel].mean() * 100),
            "duration_s": float(lens[sel].mean() * DT_CTRL),
            "offset_point_rms_cm": (float(m["point_rms_err"][sel].mean() * 100)
                                    if m["point_rms_err"] is not None else None),
        }
    return res


mjx_sim = MjxBurger()
t0 = time.time()

# ---------------------------------------------------------------- sweep
tune_refs, tune_lens, tune_fam = load(args.n_tune, seed=1)
grid = list(itertools.product(K_GRID, L_GRID))
best, sweep_rows = {}, []
for shift in (False, True):
    G, N = len(grid), len(tune_refs)
    params = np.repeat(np.array([[k, k, l] for k, l in grid], np.float32), N, axis=0)
    m, _ = run(mjx_sim, shift, np.tile(tune_refs, (G, 1, 1)), np.tile(tune_lens, G), params)
    rms = m["rms_err"].reshape(G, N)
    score = np.stack([rms[:, tune_fam == f].mean(1) for f in FAMILIES], 1).mean(1)  # equal weight per family
    for (k, l), sc in zip(grid, score):
        sweep_rows.append(dict(shift_ref=shift, k=k, l=l, mean_rms_cm=float(sc * 100)))
    i = int(np.argmin(score))
    best[shift] = grid[i]
    print(f"[sweep] shift_ref={shift}: best k={grid[i][0]} l={grid[i][1]} "
          f"mean RMS {score[i]*100:.2f} cm ({time.time()-t0:.0f}s)", flush=True)

# ------------------------------------------------------------------ test
test_refs, test_lens, test_fam = load(args.n_test, seed=2)
variants = {
    "lab8 code, defaults": (mjx_sim, False, (1.0, 0.10)),
    "lab8 code, tuned": (mjx_sim, False, best[False]),
    "center-tracking, tuned": (mjx_sim, True, best[True]),
    "center-tracking, kinematic model": (Unicycle(), True, best[True]),
}
results, example = {}, {}
for name, (sim, shift, (k, l)) in variants.items():
    params = np.tile(np.array([[k, k, l]], np.float32), (len(test_refs), 1))
    m, poses = run(sim, shift, test_refs, test_lens, params)
    example[name] = poses
    results[name] = dict(k=k, l=l, sim=sim.name, per_family=summarize(m, test_fam, test_lens))
    print(f"[test] {name} done ({time.time()-t0:.0f}s)", flush=True)

elapsed = time.time() - t0
robot_s = (2 * len(grid) * len(tune_refs) + len(variants) * len(test_refs)) * args.t_max
json.dump(dict(results=results, sweep=sweep_rows, wall_s=elapsed, robot_seconds=robot_s,
               n_test_per_family=args.n_test, n_tune_per_family=args.n_tune),
          open(OUT / "results.json", "w"), indent=1)

# --------------------------------------------------------------- summary
lines = [f"# Lab 8 baseline: {args.n_test} test trajectories per family",
         "", f"Wall time {elapsed:.0f} s for {robot_s/3600:,.0f} robot-hours simulated. "
         "Errors are of the robot center unless stated.", ""]
for name, r in results.items():
    lines += [f"## {name}: k1=k2={r['k']}, l={r['l']}, sim={r['sim']}", "",
              "| family | duration s | RMS err cm | p95 RMS cm | max err cm | contour RMS cm | final err cm "
              "| offset-point RMS cm | v/w saturated % |",
              "|---|---|---|---|---|---|---|---|---|"]
    for f, v in r["per_family"].items():
        op = "-" if v["offset_point_rms_cm"] is None else f"{v['offset_point_rms_cm']:.2f}"
        lines.append(f"| {f} | {v['duration_s']:.1f} | {v['rms_err_cm']:.2f} | {v['rms_err_p95_cm']:.2f} | "
                     f"{v['max_err_cm']:.2f} | {v['contour_rms_cm']:.2f} | {v['final_err_cm']:.2f} | {op} "
                     f"| {v['saturated_pct']:.1f} |")
    lines.append("")
(OUT / "summary.md").write_text("\n".join(lines))
print("\n".join(lines))

# -------------------------------------------------------------- examples
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, f in zip(axes.flat, FAMILIES):
    i = int(np.where(test_fam == f)[0][0])
    L = test_lens[i]
    ax.plot(test_refs[i, :L, 0], test_refs[i, :L, 1], "k--", lw=1.2, label="reference")
    for name, c in (("lab8 code, defaults", "C1"), ("lab8 code, tuned", "C2"), ("center-tracking, tuned", "C0")):
        ax.plot(example[name][i, :L, 0], example[name][i, :L, 1], c, lw=1.3, label=name)
    ax.set_title(f); ax.set_aspect("equal", "datalim"); ax.grid(alpha=0.3)
axes.flat[0].legend(loc="best", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "examples.png", dpi=100)
print("saved", OUT)
