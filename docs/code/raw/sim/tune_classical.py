"""Optuna tuning of the model-based controllers (Lab 8, pure pursuit), on the same
data and with the same score the _op RL policies (rl_*_op) were trained and picked with, so
the RL-vs-classical comparison is fair (Kunapuli et al., RSS 2025, "Leveling the
Playing Field"): until now the RL got millions of training steps and the classical
controllers ran with hand-picked numbers.

Same as the _op policies (train_rl.py --data new, tune_rl.py without --late):
    data   the _op policies' training bank: tb3sim/dataset.py, 200 paths x 10 families, seed 2000
    sims   MuJoCo (MJX, the training model) and the 50 ms delayed robot
           (DelayedUnicycle, 1 step delay, 25 ms wheel lag), fresh pose
    score  tune_rl.py's: 0.5 * (RMS error in MuJoCo + RMS error on the delayed robot)
           + 20 * (turn-command jitter on the delayed robot above 1.3x the untuned
           controller's), cm, lower is better
    future both controllers may look up to 1 s ahead on the reference, as the RL does

Tuned numbers (all defaults = the untuned controller, exactly):
    lab8_tuned  k_fwd, k_side  gains on the tracked point's error along / across the
                               robot's heading (Lab 8 uses k = 1 for both)
                preview        aim at the reference this many s ahead (0 = Lab 8);
                               this is how a classical controller uses the future
    pp_tuned    tau            lookahead time (0.4 s)
                kv             speed gain on the along-track error (4 /s)
                ld_min         floor on the lookahead distance (0.05 m)

    cd ~/tb3_project/sim && source ../.venv-sim/bin/activate
Optuna searches on every 4th training path (500 paths, about 40 s a trial); the
untuned controller and the 5 best trials are then re-scored on all 2000 paths and
the best of those is kept.

    python tune_classical.py check                 # untuned = original controllers? and timing
    python tune_classical.py tune lab8 --trials 60 # resumes if interrupted
    python tune_classical.py tune pp --trials 60
    python tune_classical.py compare               # tuned vs untuned vs RL on held-out paths
Out: runs/optuna/classical_<ctrl>.db, results/optuna_classical_<ctrl>.md,
     results/tuned_classical.json (best numbers), results/classical_vs_rl.md
"""
import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from tb3sim import dataset
from tb3sim.controllers import clip_cmd, lab8_point_offset, pure_pursuit
from tb3sim.rl import PPC, P, make_policy_rollout
from tb3sim.runners import RL_CONTROLLERS, Batch, load_layers, policy_path
from tb3sim.sim import DT_CTRL, WHEEL_R, DelayedUnicycle, MjxBurger, make_rollout, make_window_rollout
from tb3sim.trajectories import load

ROOT = Path(__file__).resolve().parent.parent
LOOK = max(P.LOOKAHEAD)                                  # 20 steps = 1 s, as far as the RL sees
TRAIN = dict(n_per_family=200, seed=2000)                # the _op policies' training bank (train_rl.py --data new)
HELDOUT = dict(n_per_family=5, seed=8000, t_max=60.0)    # tune_rl.py's tuning set, never trained on
JIT_FREE, JIT_WEIGHT = 1.3, 20.0                         # as tune_rl.py
SEARCH_STRIDE = 4                                        # search on every 4th training path (500 of 2000)
FINAL_TOP = 5                                            # then re-score this many best trials on all 2000
NAMES = {"lab8": ("k_fwd", "k_side", "preview"), "pp": ("tau", "kv", "ld_min")}
DEFAULTS = {"lab8": dict(k_fwd=P.LAB8_K, k_side=P.LAB8_K, preview=0.0),
            "pp": dict(tau=P.PP_TAU, kv=P.PP_KV, ld_min=PPC.LD_MIN)}
REAL_WHEEL = 0.19                                        # m/s, measured on the real robot
SIMS = {"MuJoCo": lambda: MjxBurger(solver_iterations=4),
        "delay 50 ms": lambda: DelayedUnicycle(delay=1, lag=0.025),
        "real-like": lambda: DelayedUnicycle(delay=1, lag=0.18, wheel_max=REAL_WHEEL / WHEEL_R)}
SCORE_SIMS = ("MuJoCo", "delay 50 ms")


# ----------------------------------------------------------------- controllers
def _at(rows, s):
    """Reference s seconds ahead, linearly interpolated between control steps."""
    x = jnp.clip(s / DT_CTRL, 0.0, rows.shape[0] - 1.001)
    i = jnp.floor(x).astype(jnp.int32)
    f = x - i
    return (1 - f) * rows[i] + f * rows[i + 1]


def lab8_tuned(pose, rows, p):
    """Lab 8 (class code, shift_ref=False) with separate gains along / across the heading
    and a preview. k_fwd = k_side = k, preview 0 is exactly Lab 8."""
    k_fwd, k_side, preview = p[0], p[1], p[2]
    r = _at(rows, preview)
    c, s = jnp.cos(pose[2]), jnp.sin(pose[2])
    ex, ey = r[0] - (pose[0] + P.L_POINT * c), r[1] - (pose[1] + P.L_POINT * s)
    v = c * r[2] + s * r[3] + k_fwd * (c * ex + s * ey)
    w = (-s * r[2] + c * r[3] + k_side * (-s * ex + c * ey)) / P.L_POINT
    return clip_cmd(v, w, P.W_MAX)


def pp_tuned(pose, rows, p):
    """Pure pursuit with its lookahead time, speed gain and lookahead floor as parameters."""
    tau, kv, ld_min = p[0], p[1], p[2]
    return PPC.pure_pursuit(pose, rows[0], _at(rows, tau), kv, w_max=P.W_MAX, xp=jnp, ld_min=ld_min)


TUNED = {"lab8": lab8_tuned, "pp": pp_tuned}


# ------------------------------------------------------------------- rollouts
def scores(refs, lens, poses, cmds):
    """Per-path RMS error of the tracked point (m) and mean |change of w| per step (rad/s)."""
    T = refs.shape[1]
    th = poses[..., 2]
    pt = poses[..., :2] + P.L_POINT * jnp.stack([jnp.cos(th), jnp.sin(th)], -1)
    err = jnp.linalg.norm(pt - refs[..., :2], axis=-1)
    act = jnp.arange(T)[None] < lens[:, None]
    rms = jnp.sqrt(jnp.where(act, err ** 2, 0).sum(1) / lens)
    dw = jnp.abs(jnp.diff(cmds[..., 1], axis=1))
    act2 = jnp.arange(T - 1)[None] < (lens - 1)[:, None]
    jit = jnp.where(act2, dw, 0).sum(1) / (lens - 1)
    sat = jnp.where(act, (jnp.abs(cmds[..., 0]) >= 0.2199) | (jnp.abs(cmds[..., 1]) >= P.W_MAX - 1e-4), 0)
    return rms, jit, sat.sum(1) / lens


_fns = {}


def runner(sim_name, ctrl, T):
    """Jitted f(refs, cens, lens, params [N,P] or None) -> (rms, jitter, sat) per path, for
    'lab8', 'pp' (original code), 'lab8_tuned', 'pp_tuned' or an RL controller."""
    key = (sim_name, ctrl, T)
    if key in _fns:
        return _fns[key]
    sim = _sims(sim_name)
    if ctrl == "lab8":
        roll = make_rollout(sim, partial(lab8_point_offset, shift_ref=False, w_max=P.W_MAX))
        go = lambda refs, cens, p, init: roll(refs, p, init)
    elif ctrl == "pp":
        roll = make_window_rollout(sim, partial(pure_pursuit, w_max=P.W_MAX), LOOK)
        go = lambda refs, cens, p, init: roll(cens, p, init)
    elif ctrl in ("lab8_tuned", "pp_tuned"):
        roll = make_window_rollout(sim, TUNED[ctrl[:-6]], LOOK)
        on_centers = ctrl == "pp_tuned"
        go = lambda refs, cens, p, init: roll(cens if on_centers else refs, p, init)
    else:
        path = policy_path(ctrl)
        layers = load_layers(path)
        roll = make_policy_rollout(sim, T, P.controller_base(ctrl), P.bounds(path),
                                   obs_version=P.obs_version(path), imu=bool(np.load(path).get("imu", 1)))
        go = lambda refs, cens, p, init: roll(layers, refs, cens, init)

    @jax.jit
    def f(refs, cens, lens, p):
        init = jnp.tile(jnp.array([[-P.L_POINT, 0.0, 0.0]], jnp.float32), (refs.shape[0], 1))
        poses, cmds = go(refs, cens, p, init)
        return scores(refs, lens, poses, cmds)

    _fns[key] = f
    return f


_sim_cache = {}


def _sims(name):
    if name not in _sim_cache:
        _sim_cache[name] = SIMS[name]()
    return _sim_cache[name]


def run(sim_name, ctrl, data, params=None, chunk=500):
    """data = (refs, cens, lens) numpy. Returns numpy (rms m, jitter, sat) per path."""
    refs, cens, lens = data
    N, T = len(lens), refs.shape[1]
    f = runner(sim_name, ctrl, T)
    if params is None and ctrl in ("lab8", "pp"):
        params = (P.LAB8_K, P.LAB8_K, P.L_POINT) if ctrl == "lab8" else (P.PP_TAU, P.PP_KV)
    p = np.tile(np.asarray(params if params is not None else [0.0], np.float32), (min(chunk, N), 1))
    out = []
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        pad = chunk - (b - a) if N > chunk else 0                # keep one shape: one compile
        sl = lambda x: np.concatenate([x[a:b], x[b - 1:b].repeat(pad, 0)]) if pad else x[a:b]
        r = f(jnp.asarray(sl(refs)), jnp.asarray(sl(cens)), jnp.asarray(sl(lens)), jnp.asarray(p))
        out.append([np.asarray(x)[:b - a] for x in r])
    return tuple(np.concatenate([o[i] for o in out]) for i in range(3))


def summary(sim_name, ctrl, data, params=None):
    rms, jit, sat = run(sim_name, ctrl, data, params)
    return dict(rms_cm=float(rms.mean() * 100), jitter=float(jit.mean()), sat=float(sat.mean()))


def score(ev, base_ev):
    a, d = SCORE_SIMS
    extra = max(0.0, ev[d]["jitter"] - JIT_FREE * base_ev[d]["jitter"])
    return 0.5 * (ev[a]["rms_cm"] + ev[d]["rms_cm"]) + JIT_WEIGHT * extra


# ---------------------------------------------------------------------- data
def bank(spec):
    refs, lens, cens = dataset.make_bank(**spec, centers=True)
    return refs.astype(np.float32), cens.astype(np.float32), lens.astype(np.int32)


def batch(names):
    return batch_of([load(n) for n in names])


def batch_of(refs_list):
    """(refs, cens, lens) for a list of [L, 6] reference arrays, padded by 1 s for the window."""
    b = Batch(refs_list)
    T = b.T + LOOK                                               # room for the 1 s window
    pad = lambda x: np.concatenate([x, x[:, -1:].repeat(LOOK, 1)], 1)
    refs, cens = pad(b.refs), pad(b.centers)
    refs[:, b.T:, 2:4] = refs[:, b.T:, 5] = 0.0                  # held: zero velocity
    cens[:, b.T:, 2:4] = cens[:, b.T:, 5] = 0.0
    assert refs.shape[1] == T
    return refs.astype(np.float32), cens.astype(np.float32), b.lens.astype(np.int32)


# -------------------------------------------------------------------- commands
def check(_):
    """The untuned 'tuned' controllers must match the original code; also times one pass."""
    data = bank(HELDOUT)
    for c in ("lab8", "pp"):
        d = tuple(DEFAULTS[c][k] for k in NAMES[c])
        for s in SCORE_SIMS:
            a = run(s, c, data)[0]
            b = run(s, c + "_tuned", data, d)[0]
            print(f"{c:4s} {s:12s} original {a.mean() * 100:.4f} cm, rewritten {b.mean() * 100:.4f} cm, "
                  f"largest per-path difference {np.abs(a - b).max() * 100:.2e} cm", flush=True)
    data = bank(TRAIN)
    print(f"training bank: {len(data[2])} paths x {data[0].shape[1]} steps", flush=True)
    for s in SCORE_SIMS:
        t0 = time.time()
        r = summary(s, "lab8_tuned", data, (1.0, 1.0, 0.0))
        t1 = time.time()
        r = summary(s, "lab8_tuned", data, (1.0, 1.0, 0.0))
        print(f"{s}: first pass {t1 - t0:.0f} s (compile), second {time.time() - t1:.0f} s: {r}", flush=True)


def tune(a):
    import optuna

    ctrl = a.ctrl
    out = ROOT / "runs" / "optuna"
    out.mkdir(parents=True, exist_ok=True)
    full = bank(TRAIN)
    data = tuple(x[::SEARCH_STRIDE] for x in full)              # 50 per family: one MuJoCo pass ~35 s, not ~145 s
    base_file = out / f"classical_base_{ctrl}.json"
    if not base_file.exists():
        base_file.write_text(json.dumps({s: summary(s, ctrl, data) for s in SCORE_SIMS}))
    base_ev = json.loads(base_file.read_text())
    print(f"untuned {ctrl} on the _op policies' training bank: {base_ev} -> score {score(base_ev, base_ev):.3f}", flush=True)

    def objective(trial):
        if ctrl == "lab8":
            p = dict(k_fwd=trial.suggest_float("k_fwd", 0.3, 10.0, log=True),
                     k_side=trial.suggest_float("k_side", 0.3, 10.0, log=True),
                     preview=trial.suggest_float("preview", 0.0, 0.3))
        else:
            p = dict(tau=trial.suggest_float("tau", 0.1, 0.95),
                     kv=trial.suggest_float("kv", 0.5, 20.0, log=True),
                     ld_min=trial.suggest_float("ld_min", 0.02, 0.3, log=True))
        vec = tuple(p[k] for k in NAMES[ctrl])
        t0 = time.time()
        ev = {s: summary(s, ctrl + "_tuned", data, vec) for s in SCORE_SIMS}
        for s, m in ev.items():
            for k, v in m.items():
                trial.set_user_attr(f"{s} {k}", v)
        j = score(ev, base_ev)
        print(f"trial {trial.number:2d}: " + ", ".join(f"{k}={v:.3g}" for k, v in p.items())
              + f" | MuJoCo {ev['MuJoCo']['rms_cm']:.3f} cm, delay {ev['delay 50 ms']['rms_cm']:.3f} cm, "
                f"jitter {ev['delay 50 ms']['jitter']:.3f} -> score {j:.3f} ({time.time() - t0:.0f} s)", flush=True)
        return j

    study = optuna.create_study(study_name=f"classical_{ctrl}", direction="minimize",
                                storage=f"sqlite:///{out / f'classical_{ctrl}.db'}", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=10))
    if len(study.trials) == 0:
        study.enqueue_trial(DEFAULTS[ctrl])                     # trial 0 = the untuned controller
    done = len([t for t in study.trials if t.state.is_finished()])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=max(0, a.trials - done))

    # Final pick on all 2000 training paths: the untuned controller and the FINAL_TOP best trials.
    ok = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: t.value)
    final_file = out / f"classical_final_{ctrl}.json"
    final = json.loads(final_file.read_text()) if final_file.exists() else {}
    full_base = final.get("untuned") or {s: summary(s, ctrl, full) for s in SCORE_SIMS}
    final["untuned"] = full_base
    for t in [ok[0] if ok[0].number == 0 else None, *[t for t in ok if t.number != 0][:FINAL_TOP]]:
        if t is None or str(t.number) in final:
            continue
        vec = tuple(t.params[k] for k in NAMES[ctrl])
        final[str(t.number)] = {s: summary(s, ctrl + "_tuned", full, vec) for s in SCORE_SIMS}
        print(f"trial {t.number} on all {len(full[2])} training paths: score "
              f"{score(final[str(t.number)], full_base):.3f}", flush=True)
        final_file.write_text(json.dumps(final))
    report(study, ctrl, base_ev, final)


def report(study, ctrl, base_ev, final):
    import optuna

    ok = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: t.value)
    fb = final["untuned"]
    full_score = {int(k): score(v, fb) for k, v in final.items() if k != "untuned"}
    b = study.trials[min(full_score, key=full_score.get)]
    A, D = SCORE_SIMS
    label = {"lab8": "Lab 8", "pp": "pure pursuit"}[ctrl]
    fin = final[str(b.number)]
    lines = [f"# Optuna tuning: {label} (same data and score as the _op RL)", "",
             f"{len(ok)} trials on the _op policies' training bank (tb3sim/dataset.py, 200 paths x 10 families, seed 2000): "
             f"searched on every {SEARCH_STRIDE}th path (50 per family), then the untuned controller and the "
             f"{FINAL_TOP} best trials re-scored on all 2000 and the best of those kept. "
             f"Score = mean of the RMS error in MuJoCo and on the 50 ms delayed robot + {JIT_WEIGHT:g} x turn-command "
             f"jitter above {JIT_FREE:g}x the untuned controller's (tune_rl.py's score; lower is better).", "",
             f"All 2000 training paths, untuned: {A} {fb[A]['rms_cm']:.3f} cm, {D} {fb[D]['rms_cm']:.3f} cm, jitter "
             f"{fb[D]['jitter']:.3f} (score {score(fb, fb):.3f}).", "",
             f"**Best: trial {b.number}**, all 2000 paths: {A} {fin[A]['rms_cm']:.3f} cm, {D} {fin[D]['rms_cm']:.3f} cm, "
             f"jitter {fin[D]['jitter']:.3f}, score {full_score[b.number]:.3f}; "
             + ", ".join(f"{k} = {v:.3g}" for k, v in b.params.items()),
             "", "Re-scored on all 2000: " + ", ".join(f"trial {k} {v:.3f}" for k, v in sorted(full_score.items(), key=lambda x: x[1])),
             "", "Search (500 paths):",
             "", f"| trial | score | {A} RMS cm | {D} RMS cm | {D} jitter | " + " | ".join(NAMES[ctrl]) + " |",
             "|---|---|---|---|---|" + "---|" * len(NAMES[ctrl])]
    for t in ok:
        u = t.user_attrs
        lines.append(f"| {t.number}{' (untuned)' if t.number == 0 else ''} | {t.value:.3f} | {u[A + ' rms_cm']:.3f} | "
                     f"{u[D + ' rms_cm']:.3f} | {u[D + ' jitter']:.3f} | "
                     + " | ".join(f"{t.params[k]:.3g}" for k in NAMES[ctrl]) + " |")
    try:
        imp = optuna.importance.get_param_importances(study)
        lines += ["", "Which numbers mattered most (fANOVA importance): " + ", ".join(f"{k} {v:.2f}" for k, v in imp.items())]
    except Exception as e:
        lines += ["", f"(importance not computed: {e})"]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"optuna_classical_{ctrl}.md").write_text("\n".join(lines) + "\n")
    best_file = ROOT / "results" / "tuned_classical.json"
    best = json.loads(best_file.read_text()) if best_file.exists() else {}
    best[ctrl] = dict(b.params, trial=b.number, score_all_2000=full_score[b.number], untuned_score_all_2000=score(fb, fb),
                      trials=len(ok))
    best_file.write_text(json.dumps(best, indent=1) + "\n")
    print("\n".join(lines[:10]), flush=True)


def compare(a):
    best = json.loads((ROOT / "results" / "tuned_classical.json").read_text())
    tuned = {c + "_tuned": tuple(best[c][k] for k in NAMES[c]) for c in ("lab8", "pp") if c in best}
    rl = [c for c in RL_CONTROLLERS if c.startswith(("rl_lab8", "rl_pp"))]
    ctrls = ["lab8", "lab8_tuned", *[c for c in rl if c.startswith("rl_lab8")],
             "pp", "pp_tuned", *[c for c in rl if c.startswith("rl_pp")]]   # pure RL is not part of the comparison
    ctrls = [c for c in ctrls if not c.endswith("_tuned") or c in tuned]
    sims = list(SIMS)
    L = ["# Tuned classical controllers vs RL (simulation)", "",
         "Tuned = Optuna on the training bank and score of the _op policies (rl_*_op) (sim/tune_classical.py). "
         "Sims: MuJoCo (training model), delay 50 ms (1 step delay, 25 ms wheel lag; the second scoring sim), "
         f"real-like (1 step delay, 0.18 s wheel lag, wheels capped at {REAL_WHEEL} m/s, as measured on the real "
         "robot; nobody was tuned or trained on it). RMS error of the tracked point in cm.", "",
         "Tuned numbers: " + "; ".join(f"{c}: " + ", ".join(f"{k} = {best[c][k]:.3g}" for k in NAMES[c])
                                       for c in ("lab8", "pp") if c in best), ""]
    ho = bank(HELDOUT)
    L += ["## 50 held-out paths (tune_rl.py's tuning set, never trained or tuned on)", "",
          "| controller | " + " | ".join(f"{s} RMS cm" for s in sims) + " | delay 50 ms jitter | real-like saturated % |",
          "|---|" + "---|" * (len(sims) + 2)]
    for c in ctrls:
        r = {s: summary(s, c, ho, tuned.get(c)) for s in sims}
        L.append(f"| {c} | " + " | ".join(f"{r[s]['rms_cm']:.3f}" for s in sims)
                 + f" | {r['delay 50 ms']['jitter']:.3f} | {100 * r['real-like']['sat']:.0f} |")
        print(L[-1], flush=True)
    for title, names in (("shared test paths", ["eight", "sine", "spiral", "star", "star_round"]),
                         ("slow paths (fit the real wheel speed)", ["sine_slow", "spiral_slow", "star_slow", "star_round_slow"])):
        data = batch(names)
        for s in ("MuJoCo", "real-like"):
            L += ["", f"## {title}, {s}", "", "| controller | " + " | ".join(names) + " | mean |",
                  "|---|" + "---|" * (len(names) + 1)]
            for c in ctrls:
                rms = run(s, c, data, tuned.get(c))[0] * 100
                L.append(f"| {c} | " + " | ".join(f"{x:.2f}" for x in rms) + f" | {rms.mean():.2f} |")
            print("\n".join(L[-len(ctrls) - 4:]), flush=True)
    (ROOT / "results" / "classical_vs_rl.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(fn=check)
    t = sub.add_parser("tune")
    t.add_argument("ctrl", choices=("lab8", "pp"))
    t.add_argument("--trials", type=int, default=60, help="total trials in the study (resumes)")
    t.set_defaults(fn=tune)
    sub.add_parser("compare").set_defaults(fn=compare)
    a = ap.parse_args()
    a.fn(a)
