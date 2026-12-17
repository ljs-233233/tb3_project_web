"""Optuna search over the RL setup of a residual policy (RL + Lab 8 or RLPP).

Each trial, Optuna proposes a setup:
    dv, dw    the largest correction the RL may add to v (m/s) and w (rad/s)
    smooth    penalty for the correction changing from one step to the next
    lr        learning rate
    hidden    neurons per hidden layer (128 or 256)
then it is trained briefly (train_rl.py --data new, --steps per trial) and
scored on a separate tuning set: 50 new x(t), y(t) paths (5 per family of
tb3sim/dataset.py, seed 8000), never used for training, validation or test.

Score (lower is better), in cm:
    0.5 * (RMS error in MuJoCo + RMS error on a robot with 50 ms delay)
    + 20 * (how much more the turn command jitters than the base controller's
            on the delayed robot, beyond 30% more)
The delayed robot (tb3sim.sim.DelayedUnicycle, 1 step delay, 25 ms wheel lag)
reproduces the zigzag the old RL + Lab 8 showed in Gazebo (jitter 0.21 vs
0.014 rad/s per step for Lab 8), so a setup that zigzags scores badly even if
it is accurate in MuJoCo.

    cd ~/tb3_project/sim && source ../.venv-sim/bin/activate
    python tune_rl.py --base lab8 --trials 16 --steps 8e6      # resumes if interrupted
    python tune_rl.py --base pp   --trials 16 --steps 8e6
Out: runs/optuna/<base>.db (study), runs/rl/optuna_<base>/trial_<n>/ (each policy),
     results/optuna_<base>.md (all trials, best setup)

--late: every trial trains with late position data (train_rl.py --late), and the
second sim is the Gazebo-like stand-in instead of the delayed robot: the 20 Hz
controller runs twice per 100 ms clock tick on a pose 50 ms old, and the second
command drives the robot for 100 ms (paired_rollout). That stand-in reproduces the
v3 zigzag seen in Gazebo; the 50 ms delayed robot did not. Separate study and
files: runs/optuna/<base>_late.db, runs/rl/optuna_late_<base>/, results/optuna_late_<base>.md
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TUNE_SET = dict(n_per_family=5, seed=8000, t_max=60.0)
SIMS = ("MuJoCo", "delay 50 ms")
SIMS_LATE = ("MuJoCo", "Gazebo-like late")
JIT_FREE = 1.3            # jitter up to 30% above the base controller's costs nothing
JIT_WEIGHT = 20.0         # cm per rad/s/step of extra jitter
V2 = dict(dv=0.02, dw=0.15, smooth=0.1, lr=3e-4, hidden=256)     # RL + Lab 8 v2 (hand-picked)
STRONG_SMOOTH = dict(dv=0.04, dw=0.434, smooth=0.883, lr=6.3e-4, hidden=256)   # big limit, strong smoothing


def sims_of(late):
    return SIMS_LATE if late else SIMS


# ------------------------------------------------------- scoring (runs JAX)
def paired_rollout(sim, T, base, bounds):
    """Gazebo-like stand-in: /clock moves in 100 ms jumps, so the 20 Hz controller runs
    twice per jump on the same pose (50 ms old) and reference time; the second command
    drives the robot for the whole 100 ms. Jitted f(layers or None, refs, cens, init)
    -> (true poses [N,T,3], commands [N,T,2]), both commands of each pair recorded."""
    import jax
    import jax.numpy as jnp

    from tb3sim.rl import AHEAD, P, base_command
    norm = jnp.array([P.V_MAX, P.W_MAX])

    def run_one(layers, ref, cen, p0):
        def ctrl(pose, t, prev):
            bc = base_command(base, pose, ref, cen, t)
            if layers is None:
                return bc
            ob = P.observe(pose, ref[jnp.minimum(t + AHEAD, T - 1)], prev, xp=jnp, base_cmd=bc)
            return jnp.stack(P.command(P.mlp(layers, ob, xp=jnp), bc, xp=jnp, dv=bounds[0], dw=bounds[1]))

        def body(c, k):
            d, prev, seen = c
            pose, t = sim.pose(d), 2 * k
            c1 = ctrl(seen, t, prev)
            c2 = ctrl(seen, t, c1 / norm)
            d_mid = sim.step(d, c2[0], c2[1])
            d = sim.step(d_mid, c2[0], c2[1])
            return (d, c2 / norm, sim.pose(d_mid)), (jnp.stack([pose, sim.pose(d_mid)]), jnp.stack([c1, c2]))

        d0 = sim.init(p0)
        _, (poses, cmds) = jax.lax.scan(body, (d0, jnp.zeros(2), sim.pose(d0)), jnp.arange(T // 2))
        return poses.reshape(-1, 3), cmds.reshape(-1, 2)

    return jax.jit(jax.vmap(run_one, in_axes=(None, 0, 0, 0)))


def evaluate(target, late=False):
    """target: a policy .npz, or 'lab8' / 'pp' (base controller with default gains).
    Returns {sim: dict(rms_cm, jitter)} on the tuning set."""
    from functools import partial

    import jax.numpy as jnp
    import numpy as np

    from tb3sim import dataset
    from tb3sim.controllers import lab8_point_offset, pure_pursuit
    from tb3sim.rl import P, make_policy_rollout
    from tb3sim.runners import LOOK, load_layers
    from tb3sim.sim import DelayedUnicycle, MjxBurger, make_rollout, make_window_rollout, metrics

    base = target if target in ("lab8", "pp") else P.base_of(target)
    refs, lens, cens = dataset.make_bank(**TUNE_SET, centers=True)
    n, T = len(lens), refs.shape[1]
    if T % 2:                                                   # paired ticks need an even length
        refs, cens, T = np.concatenate([refs, refs[:, -1:]], 1), np.concatenate([cens, cens[:, -1:]], 1), T + 1
    refs, cens, lens_j = jnp.asarray(refs), jnp.asarray(cens), jnp.asarray(lens)
    init = jnp.tile(jnp.array([[-P.L_POINT, 0.0, 0.0]], jnp.float32), (n, 1))
    out = {}
    mj = MjxBurger()
    for name, sim in zip(sims_of(late), (mj, mj if late else DelayedUnicycle(delay=1, lag=0.025))):
        if name == "Gazebo-like late":
            layers = None if target in ("lab8", "pp") else load_layers(target)
            bounds = None if layers is None else P.bounds(target)
            poses, cmds = paired_rollout(sim, T, base, bounds)(layers, refs, cens, init)
        elif target == "lab8":
            f = make_rollout(sim, partial(lab8_point_offset, shift_ref=False, w_max=P.W_MAX))
            poses, cmds = f(refs, jnp.tile(jnp.array([[1.0, 1.0, P.L_POINT]]), (n, 1)), init)
        elif target == "pp":
            f = make_window_rollout(sim, partial(pure_pursuit, w_max=P.W_MAX), LOOK)
            poses, cmds = f(cens, jnp.tile(jnp.array([[P.PP_TAU, P.PP_KV]]), (n, 1)), init)
        else:
            f = make_policy_rollout(sim, T, base, P.bounds(target))
            poses, cmds = f(load_layers(target), refs, cens, init)
        m = metrics(refs, lens_j, poses, cmds, eval_offset=jnp.full(n, P.L_POINT), w_max=P.W_MAX)
        w = np.asarray(cmds)[..., 1]
        jit = np.mean([np.abs(np.diff(w[i, :lens[i]])).mean() for i in range(n)])
        out[name] = dict(rms_cm=float(np.asarray(m["rms_err"]).mean() * 100), jitter=float(jit))
    return out


def score(ev, base_ev):
    s0, d = list(ev)                  # (MuJoCo, delayed or Gazebo-like late)
    extra = max(0.0, ev[d]["jitter"] - JIT_FREE * base_ev[d]["jitter"])
    return 0.5 * (ev[s0]["rms_cm"] + ev[d]["rms_cm"]) + JIT_WEIGHT * extra


def run_eval(target, late=False):
    """evaluate() in a fresh process, so this one never holds GPU memory during training."""
    r = subprocess.run([sys.executable, str(HERE / "tune_rl.py"), "--evaluate", str(target),
                        *(["--late"] if late else [])],
                       cwd=HERE, capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if r.returncode or not line:
        raise RuntimeError(f"evaluation of {target} failed:\n{r.stderr[-2000:]}")
    return json.loads(line[-1])


# ------------------------------------------------------------------- search
def tune(cfg):
    import optuna

    out_dir = ROOT / "runs" / "optuna"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{cfg.base}_late" if cfg.late else cfg.base
    SIM = sims_of(cfg.late)
    base_file = out_dir / f"base_{tag}.json"
    if not base_file.exists():
        base_file.write_text(json.dumps(run_eval(cfg.base, cfg.late)))
    base_ev = json.loads(base_file.read_text())
    print(f"base controller {cfg.base} on the tuning set: {base_ev}", flush=True)

    def objective(trial):
        s = dict(dv=trial.suggest_float("dv", 0.01, 0.06, log=True),
                 dw=trial.suggest_float("dw", 0.05, 0.6, log=True),
                 smooth=trial.suggest_float("smooth", 0.003, 3.0 if cfg.late else 1.0, log=True),
                 lr=trial.suggest_float("lr", 1e-4, 1e-3, log=True),
                 hidden=trial.suggest_categorical("hidden", [128, 256]))
        name = f"optuna_{'late_' if cfg.late else ''}{cfg.base}/trial_{trial.number:02d}"
        run = ROOT / "runs" / "rl" / name
        run.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "train_rl.py", "--base", cfg.base, "--data", "new", "--no-test",
               *(["--late"] if cfg.late else []),
               "--steps", str(cfg.steps), "--envs", str(cfg.envs), "--name", name, "--seed", str(trial.number),
               *[a for k, v in s.items() for a in (f"--{k}", str(v))]]
        with open(run / "train.log", "w") as log:
            r = subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode:
            raise RuntimeError(f"trial {trial.number} training failed, see {run / 'train.log'}")
        ev = run_eval(run / "policy.npz", cfg.late)
        for sim, m in ev.items():
            for k, v in m.items():
                trial.set_user_attr(f"{sim} {k}", v)
        j = score(ev, base_ev)
        print(f"trial {trial.number:2d}: " + ", ".join(f"{k}={v:.3g}" for k, v in s.items())
              + f" | {SIM[0]} {ev[SIM[0]]['rms_cm']:.3f} cm, {SIM[1]} {ev[SIM[1]]['rms_cm']:.3f} cm, "
                f"jitter {ev[SIM[1]]['jitter']:.3f} -> score {j:.3f}", flush=True)
        return j

    study = optuna.create_study(study_name=f"rl_{tag}", direction="minimize",
                                storage=f"sqlite:///{out_dir / (tag + '.db')}", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=5))
    if len(study.trials) == 0:
        study.enqueue_trial(V2)                    # start from the hand-picked v2 setup
        if cfg.late:
            study.enqueue_trial(STRONG_SMOOTH)     # and the big-limit, strong-smoothing setup
    done = len([t for t in study.trials if t.state.is_finished()])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=max(0, cfg.trials - done), catch=(RuntimeError,))
    report(study, cfg, base_ev)


def report(study, cfg, base_ev):
    import optuna

    S0, S1 = sims_of(cfg.late)
    ok = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: t.value)
    b = study.best_trial
    label = {"lab8": "RL + Lab 8", "pp": "RLPP (RL + pure pursuit)"}[cfg.base]
    if cfg.late:
        how = ("trained with late position data (train_rl.py --late). Scored on 50 tuning paths never used for "
               "training: score = mean of the RMS error in MuJoCo (fresh pose) and in the Gazebo-like stand-in "
               "(controller runs twice per 100 ms tick on a 50 ms old pose) + ")
        named = {0: "v2 setup", 1: "big limit, strong smoothing"}
    else:
        how = ("Scored on 50 tuning paths never used for training: score = mean of the RMS error in MuJoCo and "
               "on a 50 ms delayed robot + ")
        named = {0: "v2 setup"}
    lines = [f"# Optuna search: {label}{' (late position data)' if cfg.late else ''}", "",
             f"{len(ok)} trials, {cfg.steps:.0e} training steps each, new dataset (tb3sim/dataset.py), " + how
             + f"{JIT_WEIGHT:g} x turn-command jitter above {JIT_FREE:g}x the base controller's (lower is better).",
             "",
             f"Base controller alone: {S0} {base_ev[S0]['rms_cm']:.3f} cm, {S1} "
             f"{base_ev[S1]['rms_cm']:.3f} cm, jitter {base_ev[S1]['jitter']:.3f} rad/s per step "
             f"(score {score(base_ev, base_ev):.3f}).", "",
             f"**Best: trial {b.number}**, score {b.value:.3f}: " + ", ".join(f"{k} = {v:.3g}" for k, v in b.params.items()),
             "", f"| trial | score | {S0} RMS cm | {S1} RMS cm | {S1} jitter | dv m/s | dw rad/s | smooth | lr | hidden |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for t in ok:
        p, u = t.params, t.user_attrs
        lines.append(f"| {t.number}{' (' + named[t.number] + ')' if t.number in named else ''} | {t.value:.3f} | "
                     f"{u[S0 + ' rms_cm']:.3f} | {u[S1 + ' rms_cm']:.3f} | {u[S1 + ' jitter']:.3f} | "
                     f"{p['dv']:.3f} | {p['dw']:.3f} | {p['smooth']:.3g} | {p['lr']:.2e} | {p['hidden']} |")
    try:
        imp = optuna.importance.get_param_importances(study)
        lines += ["", "Which settings mattered most (Optuna fANOVA importance): "
                  + ", ".join(f"{k} {v:.2f}" for k, v in imp.items())]
    except Exception as e:                                        # needs enough trials
        lines += ["", f"(importance not computed: {e})"]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"optuna_{'late_' if cfg.late else ''}{cfg.base}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", choices=("lab8", "pp"))
    ap.add_argument("--trials", type=int, default=16, help="total trials in the study (resumes)")
    ap.add_argument("--steps", type=float, default=8e6, help="training steps per trial")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--late", action="store_true", help="train with late position data, score on the Gazebo-like stand-in")
    ap.add_argument("--evaluate", help=argparse.SUPPRESS)          # internal: score one policy / base
    a = ap.parse_args()
    if a.evaluate:
        print(json.dumps(evaluate(a.evaluate, a.late)))
    else:
        tune(a)
