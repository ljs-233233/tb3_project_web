"""The team's simulation benchmarks, re-run from the repo's own code with the policy files of the
time (Gen A, Nov 22-24) and of Dec 9 (Gen B), plus extra metrics. Ported from the simulation fact
sheet's reproduction scripts; nothing is written into the repo (the path sets are rebuilt in
memory instead of with the caching helpers rl.make_bank / dataset.make_bank).

gen_a     results/controllers_compare.md (sim/benchmark_controllers.py, Nov 24): Lab 8 (k = 1 and the
          best k of the grid), pure pursuit (0.4 s, 4 /s and the best of the 40-pair grid), pure RL
          (rl_pure, 3f2d25d), RL + Lab 8 v1 and RL + PP v1 (6c32ea0) on the 4 shared paths with the
          FULL-size star (trajectories/star_full.npz), in MuJoCo (MjxBurger()), the ideal unicycle (with
          and without the wheel cap) and the unicycle with 50 / 100 / 150 ms command delay + 25 ms lag.
residual  results/residual_check.md part 1 (sim/check_residual.py): base vs + RL residual (v1) on 100
          held-out paths (rl.make_bank(20, 7000, 60): 20 each of figure8 / random / tight / sine / spiral),
          MuJoCo.
gen_b     results/classical_vs_rl.md (sim/tune_classical.py compare, Dec 9): Lab 8, Lab 8 tuned, PP, PP
          tuned and the Dec 9 / v3 (_op) / v4 (_smo) residual policies, plus v5 and pure RL (not in the
          md), on the 50 held-out paths (dataset.make_set(5, 8000, t_max=60)), the 5 shared paths (half
          star) and the 4 slow paths, in MuJoCo (MjxBurger(solver_iterations=4)), the 50 ms delay model and
          the real-like model (tune_classical.SIMS).
Run time: about 18 minutes on 4 CPU cores (gen_a 4, residual 6, gen_b 8).
Out (.cache/out/): bench_gen_a.csv, bench_gen_a_sweeps.csv, bench_residual.csv, bench_gen_b.csv
    python -B 17_sim_benchmarks.py [gen_a,residual,gen_b]
"""
import sys

sys.dont_write_bytecode = True
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from functools import partial  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

sys.path.insert(0, str(C.SIM))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import tune_classical as tc  # noqa: E402  (imports only; its functions that write files are not called)
from tb3sim import dataset, rl  # noqa: E402
from tb3sim.controllers import lab8_point_offset, pure_pursuit  # noqa: E402
from tb3sim.rl import P, SETTLE, center_refs, make_policy_rollout, pad  # noqa: E402
from tb3sim.runners import Batch, load_layers, run  # noqa: E402
from tb3sim.sim import DT_CTRL, DelayedUnicycle, MjxBurger, Unicycle, make_rollout, make_window_rollout, metrics  # noqa: E402
from tb3sim.trajectories import DEFAULT_LIMITS, _normalize, load, make_batch, resample, time_parameterize  # noqa: E402

PARTS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["gen_a", "residual", "gen_b"]
T0 = time.time()


def log(msg):
    print(f"{msg}  ({time.time() - T0:.0f} s)", flush=True)


def per_path(m, names, **extra):
    """rows from a runners.run / sim.metrics result for K = 1 (first axis), cm / %"""
    out = []
    for i, n in enumerate(names):
        out.append(dict(**extra, path=n, rms_cm=float(np.asarray(m["rms_err"])[0][i]) * 100,
                        max_cm=float(np.asarray(m["max_err"])[0][i]) * 100,
                        contour_cm=float(np.asarray(m["contour_rms"])[0][i]) * 100,
                        sat_pct=float(np.asarray(m["sat_frac"])[0][i]) * 100))
    return out


# ------------------------------------------------------------------ Gen A (controllers_compare.md)
if "gen_a" in PARTS:
    names = ["eight", "star_full", "sine", "spiral"]
    batch = Batch([load(n) for n in names])
    mjx = MjxBurger()
    sweeps = []
    K_GRID = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
    m_k, _ = run(mjx, "lab8", batch, params=[(k, k, P.L_POINT) for k in K_GRID])
    for k, v in zip(K_GRID, np.asarray(m_k["rms_err"]).mean(1) * 100):
        sweeps.append(dict(sweep="lab8 gain k (k1 = k2)", setting=f"k={k:g}", mean_rms_cm=float(v)))
    PP_GRID = list(itertools.product([0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0], [0.5, 1.0, 2.0, 4.0, 8.0]))
    m_pp, _ = run(mjx, "pp", batch, params=PP_GRID)
    pp_means = np.asarray(m_pp["rms_err"]).mean(1) * 100
    for (tau, kv), v in zip(PP_GRID, pp_means):
        sweeps.append(dict(sweep="pure pursuit (tau s, kv 1/s)", setting=f"tau={tau:g},kv={kv:g}", mean_rms_cm=float(v)))
    pd.DataFrame(sweeps).to_csv(C.OUT / "bench_gen_a_sweeps.csv", index=False, float_format="%.8g")
    best_k = K_GRID[int(np.argmin(np.asarray(m_k["rms_err"]).mean(1)))]
    best_pp = PP_GRID[int(np.argmin(pp_means))]
    log(f"gen_a grids: best k {best_k}, best pure pursuit {best_pp}")
    entries = [("lab8", "lab8", (1.0, 1.0, P.L_POINT)), ("lab8_k8", "lab8", (8.0, 8.0, P.L_POINT)),
               ("pp", "pp", (P.PP_TAU, P.PP_KV)), ("pp_best", "pp", tuple(best_pp)),
               ("rl_pure", "rl", None), ("rl_lab8_v1", "rl_lab8", None), ("rl_pp_v1", "rl_pp", None)]
    sims = {"MuJoCo": mjx, "ideal": Unicycle(), "ideal, no wheel cap": Unicycle(wheel_max=1e3)}
    for d in (1, 2, 3):
        sims[f"delay {d * 50} ms"] = DelayedUnicycle(delay=d, lag=0.025)
    rows = []
    for key, ctrl, params in entries:
        for sname, sim in sims.items():
            if ctrl.startswith("rl"):
                m, _ = run(sim, ctrl, batch, policy=C.POLICY[key])
            else:
                m, _ = run(sim, ctrl, batch, params=[params])
            rows += per_path(m, names, generation="A", path_set="4 shared paths (full star)", sim=sname, ckey=key,
                             params="" if params is None else ",".join(f"{p:g}" for p in params))
        log(f"gen_a {key}")
        jax.clear_caches()
    pd.DataFrame(rows).to_csv(C.OUT / "bench_gen_a.csv", index=False, float_format="%.8g")

# ------------------------------------------------------------------ v1 residual check (residual_check.md part 1)
if "residual" in PARTS:
    def old_bank(n_per_family, seed, t_max):
        """rl.make_bank's paths (figure8, random, tight, sine, spiral), without its cache file."""
        trajs = []
        for i, f in enumerate(("figure8", "random", "tight")):
            refs, lens = make_batch(f, n_per_family, DT_CTRL, t_max, seed=seed + i)
            trajs += [r[:n] for r, n in zip(refs, lens)]
        rng = np.random.default_rng(seed + 10)
        for shape in (rl._random_sine, rl._random_spiral):
            for _ in range(n_per_family):
                trajs.append(time_parameterize(_normalize(resample(shape(rng), 0.002)), DT_CTRL, **DEFAULT_LIMITS))
        return trajs

    held = Batch([t.astype(np.float32) for t in old_bank(20, 7000, 60.0)])
    fam = np.repeat(["figure8", "random", "tight", "sine", "spiral"], 20)
    sim = MjxBurger()
    rows = []
    for c in ("lab8", "rl_lab8_v1", "pp", "rl_pp_v1"):
        if c.startswith("rl"):
            m, _ = run(sim, c[:-3], held, policy=C.POLICY[c])
        else:
            m, _ = run(sim, c, held)
        for i in range(len(fam)):
            rows.append(dict(generation="A", path_set="100 held-out paths", sim="MuJoCo", ckey=c, path=f"{fam[i]}_{i % 20:02d}",
                             family=fam[i], rms_cm=float(np.asarray(m["rms_err"])[0][i]) * 100))
        log(f"residual {c}")
        jax.clear_caches()
    pd.DataFrame(rows).to_csv(C.OUT / "bench_residual.csv", index=False, float_format="%.8g")

# ------------------------------------------------------------------ Gen B (classical_vs_rl.md)
if "gen_b" in PARTS:
    best = json.loads((C.ROOT / "results/tuned_classical.json").read_text())
    TUNED = {c + "_tuned": tuple(best[c][k] for k in tc.NAMES[c]) for c in ("lab8", "pp")}
    # tune_classical controller name -> website controller key (policy file pinned in common.POLICY_SPECS)
    CTRLS = {"lab8": "lab8", "lab8_tuned": "lab8_tuned", "rl_lab8": "rl_lab8_dec9", "rl_lab8_op": "rl_lab8_op",
             "rl_lab8_smo": "rl_lab8_smo", "pp": "pp", "pp_tuned": "pp_tuned", "rl_pp": "rl_pp_dec9",
             "rl_pp_op": "rl_pp_op", "rl_pp_smo": "rl_pp_smo", "rl_lab8_v5": "rl_lab8_v5", "rl_pp_v5": "rl_pp_v5",
             "rl": "rl_pure"}

    def heldout():
        trajs = [t for _, t in dataset.make_set(5, 8000, t_max=60.0)]
        lens = np.array([len(t) for t in trajs])
        T = lens.max() + int(SETTLE / DT_CTRL) + max(P.LOOKAHEAD)
        refs = np.stack([pad(t, T) for t in trajs])
        cens = center_refs(refs, lens)
        fams = [f for f, _ in dataset.make_set(5, 8000, t_max=60.0)]
        return (refs.astype(np.float32), cens.astype(np.float32), lens.astype(np.int32)), fams

    _f = {}

    def evaluate(sim_name, ctrl, data):
        refs, cens, lens = data
        N, T = len(lens), refs.shape[1]
        key = (sim_name, ctrl, T)
        sim = tc._sims(sim_name)
        if key not in _f:
            if ctrl == "lab8":
                roll = make_rollout(sim, partial(lab8_point_offset, shift_ref=False, w_max=P.W_MAX))
                go = lambda r, c, p, i, roll=roll: roll(r, p, i)
            elif ctrl == "pp":
                roll = make_window_rollout(sim, partial(pure_pursuit, w_max=P.W_MAX), tc.LOOK)
                go = lambda r, c, p, i, roll=roll: roll(c, p, i)
            elif ctrl in ("lab8_tuned", "pp_tuned"):
                roll = make_window_rollout(sim, tc.TUNED[ctrl[:-6]], tc.LOOK)
                onc = ctrl == "pp_tuned"
                go = lambda r, c, p, i, onc=onc, roll=roll: roll(c if onc else r, p, i)
            else:
                path = C.POLICY[CTRLS[ctrl]]
                layers = load_layers(path)
                roll = make_policy_rollout(sim, T, P.controller_base(ctrl), P.bounds(path), obs_version=P.obs_version(path),
                                           imu=bool(np.load(path).get("imu", 1)))
                go = lambda r, c, p, i, layers=layers, roll=roll: roll(layers, r, c, i)

            @jax.jit
            def f(r, c, ln, p):
                init = jnp.tile(jnp.array([[-P.L_POINT, 0.0, 0.0]], jnp.float32), (r.shape[0], 1))
                poses, cmds = go(r, c, p, init)
                m = metrics(r, ln, poses, cmds, eval_offset=jnp.full(r.shape[0], P.L_POINT), w_max=P.W_MAX)
                dw = jnp.abs(jnp.diff(cmds[..., 1], axis=1))
                act2 = jnp.arange(T - 1)[None] < (ln - 1)[:, None]
                m["jitter"] = jnp.where(act2, dw, 0).sum(1) / (ln - 1)
                return m
            _f[key] = f
        if ctrl in ("lab8", "pp"):
            params = (P.LAB8_K, P.LAB8_K, P.L_POINT) if ctrl == "lab8" else (P.PP_TAU, P.PP_KV)
        else:
            params = TUNED.get(ctrl, (0.0,))
        p = np.tile(np.asarray(params, np.float32), (N, 1))
        m = _f[key](jnp.asarray(refs), jnp.asarray(cens), jnp.asarray(lens), jnp.asarray(p))
        out = {k: np.asarray(v) for k, v in m.items()}
        _f.pop(key)                 # each compiled rollout is used once: free it (memory)
        jax.clear_caches()
        return out

    shared5 = ["eight", "sine", "spiral", "star", "star_round"]
    slow4 = ["sine_slow", "spiral_slow", "star_slow", "star_round_slow"]
    ho, ho_fams = heldout()
    sets = {"5 shared paths (half star)": (tc.batch(shared5), shared5),
            "4 slow paths": (tc.batch(slow4), slow4),
            "50 held-out paths": (ho, [f"{f}_{i % 5}" for i, f in enumerate(ho_fams)])}
    rows = []
    for sname in ("MuJoCo", "delay 50 ms", "real-like"):
        for setname, (data, names) in sets.items():
            for c, ck in CTRLS.items():
                m = evaluate(sname, c, data)
                for i, n in enumerate(names):
                    rows.append(dict(generation="B", path_set=setname, sim=sname, ckey=ck, path=n,
                                     rms_cm=float(m["rms_err"][i]) * 100, max_cm=float(m["max_err"][i]) * 100,
                                     contour_cm=float(m["contour_rms"][i]) * 100, sat_pct=float(m["sat_frac"][i]) * 100,
                                     jitter=float(m["jitter"][i])))
                log(f"gen_b {setname:28s} {sname:12s} {c:12s} mean rms {100 * np.mean(m['rms_err']):.3f} cm")
    pd.DataFrame(rows).to_csv(C.OUT / "bench_gen_b.csv", index=False, float_format="%.8g")
log("done")
