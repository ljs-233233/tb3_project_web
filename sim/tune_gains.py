"""Automatic gain tuning of the classical controllers with Optuna, on the GPU.

    cd ~/tb3_project/sim && source ../.venv-sim/bin/activate
    python tune_gains.py --smoke                      # quick check that everything runs (~10 min)
    python tune_gains.py --trials 1024 --publish      # full tuning of all four variants
    python tune_gains.py --variants pp_terrain pp_imu_terrain  # only pure pursuit

Variants (each its own Optuna study, same budget, same objective):
    lab8_int_terrain  Lab 8 + integral action (k1, k2, ki, i_max), no IMU
    lab8_imu_terrain  the same + IMU slope feedforward (c_v, c_w) + tip guard (not tuned: physics)
    pp_terrain        pure pursuit (tau, kv), no IMU
    pp_imu_terrain    the same + IMU slope feedforward (c_v, c_w) + tip guard
The scored point (0.10 m ahead of the robot) is fixed, as for every controller.

Batched: each round, Optuna's TPE sampler proposes --batch parameter sets
(study.ask); all of them drive all tuning paths in ONE parallel MJX rollout,
then the scores go back (study.tell). The default parameters are trial 0, so
the defaults compete in the final pick; the IMU variants also start from the
tuned no-IMU gains (feedforward 0), which compete in their final pick too (tune
the no-IMU one first). The final pick re-evaluates the top trials several times
(the contact physics is slightly chaotic, so one evaluation flatters lucky trials).

Tuning set: random paths from the RL training set (tb3sim/dataset.py, 10 families x 200,
the same as train_rl.py --data new; never the four shared trajectories), cut to
--seconds, placed on the TRAINING world (terrain.make_world(0)) with the robot
on flat floor and as much of the path over terrain as possible. Same paths and
same randomized robots (--dr) for every trial. Held-out worlds and the printed
course are only used by benchmark_terrain.py.

Objective (lower is better): mean RMS error of the 0.10 m point (cm)
    + 50 x tipped fraction + 20 x scrape fraction + 5 x caster-lifted fraction
    + 2 x fraction of time at the v/w limits.

Out: runs/tune/<variant>.db (Optuna study, resumable; optuna-dashboard can open it),
     runs/tune/tuned_gains.json, runs/tune/<variant>_history.png
     --publish copies tuned_gains.json to policies/ (read by benchmark_terrain.py and the ROS node).
"""
import argparse
import json
import shutil
import time
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import optuna

from tb3sim import dataset, terrain
from tb3sim.controllers import PPC, RL_ROWS, SENSOR_CONTROLLERS, lab8_imu, sensor_refs
from tb3sim.rl import pad
from tb3sim.sim import DT_CTRL, MjxBurger, make_sensor_rollout, metrics
from tb3sim.trajectories import ROOT

OUT = ROOT / "runs" / "tune"

# name -> (controller key, defaults, search space {index: (low, high, log)})
VARIANTS = {
    "lab8_int_terrain": ("lab8", lab8_imu.DEFAULT, {0: (0.3, 6.0, True), 1: (0.3, 6.0, True), 2: (0.0, 4.0, False),
                                              3: (0.005, 0.2, True)}),
    "lab8_imu_terrain": ("lab8", lab8_imu.DEFAULT_IMU, {0: (0.3, 6.0, True), 1: (0.3, 6.0, True), 2: (0.0, 4.0, False),
                                            3: (0.005, 0.2, True), 4: (-0.3, 0.3, False), 5: (-3.0, 3.0, False)}),
    # tau stays within the 1 s of reference rows the rollout hands the controller
    "pp_terrain": ("pp", PPC.DEFAULT, {0: (0.1, 1.0, False), 1: (0.5, 12.0, True)}),
    "pp_imu_terrain": ("pp", PPC.DEFAULT_IMU, {0: (0.1, 1.0, False), 1: (0.5, 12.0, True), 2: (-0.3, 0.3, False),
                                   3: (-3.0, 3.0, False)}),
}
NAMES = {"lab8": lab8_imu.NAMES, "pp": PPC.NAMES}
NO_IMU = {"lab8_imu_terrain": "lab8_int_terrain", "pp_imu_terrain": "pp_terrain"}   # IMU variant -> its no-IMU twin


def tuning_set(n_paths, seconds, seed=7):
    """Random training paths cut to `seconds`, placed on the training world.
    refs come back with the center reference appended ([N, T, 12], sensor_refs)."""
    refs, lens = dataset.make_bank(200, seed=2000)   # the same 2000 paths train_rl.py --data new uses
    rng = np.random.default_rng(seed)
    world = terrain.make_world(0)
    idx = rng.choice(len(refs), n_paths, replace=False)
    n = int(seconds / DT_CTRL)
    T = n + 20 + RL_ROWS
    out, init, frac = [], [], []
    for i in idx:
        r = refs[i, :min(n, lens[i])]
        placed, start, f = terrain.place_path(pad(r, T), world, rng)
        out.append(placed)
        init.append(start)
        frac.append(f)
    lens = np.array([min(n, lens[i]) for i in idx])
    return world, sensor_refs(np.stack(out), lens), lens, np.stack(init).astype(np.float32), float(np.mean(frac))


def objective_values(out, refs, lens):
    m = metrics(jnp.asarray(refs[..., :6]), jnp.asarray(lens), out["poses"], out["cmds"],
                eval_offset=jnp.full(len(refs), 0.10), w_max=2.0)
    rms = np.asarray(m["rms_err"]) * 100
    return (rms, np.asarray(out["tipped"]), np.asarray(out["scrape"]), np.asarray(m["sat_frac"]),
            np.asarray(out["lifted"]))


def tune(variant, cfg, world_data, sim, rollouts, gains):
    ctrl_key, default, space = VARIANTS[variant]
    world, refs, lens, init, _ = world_data
    names = NAMES[ctrl_key]
    P = len(default)
    n_paths = len(refs)
    storage = f"sqlite:///{OUT / f'{variant}.db'}"
    sampler = optuna.samplers.TPESampler(multivariate=True, constant_liar=True, seed=cfg.seed)
    study = optuna.create_study(study_name=variant, storage=storage, sampler=sampler, direction="minimize",
                                load_if_exists=True)
    if len(study.trials) == 0:
        clip = lambda i, x: float(min(max(x, space[i][0]), space[i][1]))       # noqa: E731
        study.enqueue_trial({names[i]: clip(i, default[i]) for i in space})
        base = gains.get(NO_IMU.get(variant, ""))
        if variant in NO_IMU and base:   # start from the tuned no-IMU gains, feedforward off
            study.enqueue_trial({names[i]: clip(i, base["params"][i]) for i in space})
    rollout = rollouts[ctrl_key]
    dr_keys = jax.random.split(jax.random.PRNGKey(cfg.seed + 1), n_paths)
    B = cfg.batch
    big_refs = np.tile(refs, (B, 1, 1))
    big_init = np.tile(init, (B, 1))
    big_keys = jnp.tile(dr_keys, (B, 1))
    big_lens = np.tile(lens, B)

    def evaluate(params):
        """Objective per row of params [B, P] (all rows in one batched rollout)."""
        out = rollout(big_refs, np.repeat(params, n_paths, 0), big_init, big_keys)
        rms, tip, scr, sat, lift = objective_values(out, big_refs, big_lens)
        rms, tip, scr, sat, lift = (x.reshape(len(params), n_paths) for x in (rms, tip, scr, sat, lift))
        score = rms.mean(1) + 50 * tip.mean(1) + 20 * scr.mean(1) + 5 * lift.mean(1) + 2 * sat.mean(1)
        return np.where(np.isfinite(score), score, 1e6), rms.mean(1), tip.mean(1)

    done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    t0 = time.time()
    while done < cfg.trials:
        trials = [study.ask() for _ in range(B)]
        params = np.tile(np.array(default, np.float32), (B, 1))
        for b, tr in enumerate(trials):
            for i, (lo, hi, log) in space.items():
                params[b, i] = tr.suggest_float(names[i], lo, hi, log=log)
        score, rms, tip = evaluate(params)
        for b, tr in enumerate(trials):
            tr.set_user_attr("rms_cm", float(rms[b]))
            tr.set_user_attr("tipped", float(tip[b]))
            study.tell(tr, float(score[b]))
        done += B
        best = study.best_trial
        print(f"[{variant}] {done:5d} trials, {time.time() - t0:5.0f} s | best {best.value:.3f} "
              f"(RMS {best.user_attrs['rms_cm']:.3f} cm) {best.params}", flush=True)

    # Final pick: the contact physics is slightly chaotic (float rounding that depends
    # on the batch layout changes paths by ~0.5 mm), so a single evaluation flatters
    # lucky trials. Re-evaluate the top trials, the defaults and (IMU variants) the
    # no-IMU winner REPEATS times each, in different batch slots, and keep the best mean.
    def vec(params_dict):
        p = np.array(default, np.float32)
        for i in space:
            p[i] = params_dict[names[i]]
        return p
    done_trials = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE],
                         key=lambda t: t.value)
    cands = [("default", np.array(default, np.float32))]
    base = gains.get(NO_IMU.get(variant, ""))
    if variant in NO_IMU and base:          # its tuned gains, with this variant's fixed entries (guard on)
        cands.append(("no-IMU winner", vec(dict(zip(names, base["params"])))))
    cands += [(f"trial {t.number}", vec(t.params)) for t in done_trials[:cfg.final_top]]
    reps = max(1, B // len(cands))
    mat = np.tile(np.stack([c[1] for c in cands]), (reps, 1))
    pad_rows = B - len(mat)
    if pad_rows > 0:
        mat = np.concatenate([mat, np.tile(mat[:1], (pad_rows, 1))])
    score, rms, _ = evaluate(mat[:B])
    score = score[:reps * len(cands)].reshape(reps, len(cands)).mean(0)
    rms = rms[:reps * len(cands)].reshape(reps, len(cands)).mean(0)
    k = int(np.argmin(score))
    p = [float(x) for x in cands[k][1]]
    print(f"[{variant}] final pick ({reps} repeats each): {cands[k][0]} objective {score[k]:.3f} "
          f"(defaults {score[0]:.3f})", flush=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ax = optuna.visualization.matplotlib.plot_optimization_history(study)
        ax.set_yscale("log")
        plt.gcf().set_size_inches(8, 4.5)
        plt.savefig(OUT / f"{variant}_history.png", dpi=100, bbox_inches="tight")
        plt.close("all")
    except Exception as e:                     # plotting is optional
        print("plot skipped:", e)
    return dict(controller=ctrl_key, params=p, names=list(names), picked=cands[k][0],
                objective=float(score[k]), rms_cm=float(rms[k]), default_objective=float(score[0]),
                trials=len(study.trials))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--trials", type=int, default=1024, help="trials per variant")
    ap.add_argument("--batch", type=int, default=128, help="trials evaluated in parallel")
    ap.add_argument("--paths", type=int, default=8, help="tuning paths per trial")
    ap.add_argument("--seconds", type=float, default=20.0, help="length of each tuning path")
    ap.add_argument("--no-dr", action="store_true", help="tune on the nominal robot only")
    ap.add_argument("--final-top", type=int, default=8, help="top trials re-evaluated for the final pick")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="tiny run: 2 rounds of 16 trials, 4 paths of 10 s")
    ap.add_argument("--fresh", action="store_true", help="delete earlier studies of these variants first")
    ap.add_argument("--publish", action="store_true", help="copy tuned_gains.json to policies/")
    cfg = ap.parse_args()
    if cfg.smoke:
        cfg.trials, cfg.batch, cfg.paths, cfg.seconds = 32, 16, 4, 10.0
    OUT.mkdir(parents=True, exist_ok=True)
    if cfg.fresh or cfg.smoke:
        for v in cfg.variants:
            (OUT / f"{v}.db").unlink(missing_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

    data = tuning_set(cfg.paths, cfg.seconds)
    print(f"tuning set: {cfg.paths} paths of {cfg.seconds:.0f} s on the training world, "
          f"{data[4] * 100:.0f} % over terrain; DR {not cfg.no_dr}; {cfg.batch} trials per round", flush=True)
    sim = MjxBurger(world=data[0], motor="pi", dr=not cfg.no_dr, solver_iterations=4)
    rollouts = {k: make_sensor_rollout(sim, *SENSOR_CONTROLLERS[k]) for k in {VARIANTS[v][0] for v in cfg.variants}}

    path = OUT / "tuned_gains.json"
    gains = json.loads(path.read_text()) if path.exists() and not cfg.smoke else {}
    for v in cfg.variants:
        gains[v] = tune(v, cfg, data, sim, rollouts, gains)
        print(f"[{v}] best objective {gains[v]['objective']:.3f} (defaults {gains[v]['default_objective']:.3f}): "
              f"{dict(zip(gains[v]['names'], np.round(gains[v]['params'], 4)))}", flush=True)
        gains[v]["tuning"] = dict(paths=cfg.paths, seconds=cfg.seconds, dr=not cfg.no_dr, smoke=cfg.smoke)
        path.write_text(json.dumps(gains, indent=1))
    print("saved", path)
    if cfg.publish:
        (ROOT / "policies").mkdir(exist_ok=True)
        shutil.copy(path, ROOT / "policies" / "tuned_gains.json")
        for v in cfg.variants:
            if (OUT / f"{v}_history.png").exists():
                shutil.copy(OUT / f"{v}_history.png", ROOT / "results" / f"tune_{v}_history.png")
        print("published to policies/tuned_gains.json")


if __name__ == "__main__":
    main()
