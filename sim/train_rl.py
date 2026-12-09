"""Train an RL tracking policy with PPO on the MuJoCo (MJX) Burger, on the GPU.

    cd ~/tb3_project/sim && source ../.venv-sim/bin/activate
    python train_rl.py --steps 2e6 --name smoke   # quick check that everything runs
    python train_rl.py --eval-only ../policies/rl_lab8_op.npz
    # flat floor, residual on Lab 8 with hand-set settings -> policies/rl_lab8_flat_hand.npz
    python train_rl.py --base lab8 --steps 2e7 --envs 4096 --tag flat_hand --publish
    # uneven terrain, with IMU                             -> policies/rl_lab8_terrain.npz
    python train_rl.py --base lab8 --terrain --dr --publish
    python train_rl.py --base pp --terrain --dr --no-imu --publish   # -> policies/rl_pp_terrain_noimu.npz

Policy names (see rl_policy.py): --publish writes policies/rl_<base>_<tag>.npz
(rl_<tag>.npz... for pure RL: rl_pure_<tag>.npz); the tag defaults to 'terrain' /
'terrain_noimu' with --terrain. It never overwrites an existing policy: pick a new --tag.
Training paths: --data new (default) = tb3sim/dataset.py, 10 families x 200, the
paths the _op policies (rl_lab8_op, rl_pp_op) and the Optuna-tuned classical
controllers used; --data old = rl.make_bank (5 families x 200).

--base none (pure RL): a neural network outputs (v, w) directly; there is no
controller inside it. --base lab8 / pp (RLPP-style residual): the network adds
a bounded correction (|dv| <= 0.05 m/s, |dw| <= 0.5 rad/s) to Lab 8 or pure
pursuit. Its last layer starts near zero, so training starts from the base
controller. See tb3sim/rl.py for the environment and reward, and
ros2_ws/src/tb3_tracking/tb3_tracking/rl_policy.py for what the policy sees.

Algorithm: PPO (Schulman et al. 2017), thousands of robots simulated in parallel.
Each iteration: every robot drives UNROLL steps with the current policy (plus
exploration noise), then the network is updated a few times on that data.
The policy with the best error on a held-out validation set of random paths is
kept (the four shared trajectories are only used for the final test).

--terrain trains on the height-map world (tb3sim/terrain.py, seed 0) with the
velocity-PI motor; the policy then also observes the IMU and odom (observation
version 2). Every episode starts on flat floor. The final test here is on the
flat floor (same motor); benchmark_terrain.py tests on held-out terrain.

Out: runs/rl/<name>/{policy.npz, log.csv, eval.md, eval.json, paths.png, config.json}
     --publish also copies policy.npz to policies/<policy name>.npz and the eval to results/
"""
import argparse
import json
import shutil
import time

import jax
import jax.numpy as jnp
import numpy as np

from tb3sim import dataset, terrain
from tb3sim.rl import LATE, P, TrackEnv, center_refs, make_bank, make_policy_rollout
from tb3sim.runners import LABEL, Batch
from tb3sim.runners import run as run_controller
from tb3sim.sim import MjxBurger, metrics
from tb3sim.trajectories import ROOT, SHARED, load

CONTROLLER_OF = {"none": "rl", "lab8": "rl_lab8", "pp": "rl_pp"}


def policy_name_of(base, tag):
    """File stem in policies/: rl_pure_<tag>, rl_lab8_<tag>, rl_pp_<tag> (no tag: rl_pure, rl_lab8, rl_pp)."""
    return {"none": "rl_pure", "lab8": "rl_lab8", "pp": "rl_pp"}[base] + (f"_{tag}" if tag else "")

tmap = jax.tree_util.tree_map


# ----------------------------------------------------------------- networks
def init_mlp(key, sizes, last_scale):
    layers = []
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key)
        scale = last_scale if i == len(sizes) - 2 else 1.0
        layers.append((jax.random.normal(k, (m, n)) * scale / jnp.sqrt(m), jnp.zeros(n)))
    return layers


def logprob(mu, log_std, a):
    return jnp.sum(-0.5 * ((a - mu) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), -1)


def adam(params, grads, opt, lr, b1=0.9, b2=0.999, eps=1e-8):
    t = opt["t"] + 1
    m = tmap(lambda m, g: b1 * m + (1 - b1) * g, opt["m"], grads)
    v = tmap(lambda v, g: b2 * v + (1 - b2) * g * g, opt["v"], grads)
    params = tmap(lambda p, m, v: p - lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps),
                  params, m, v)
    return params, dict(m=m, v=v, t=t)


# ---------------------------------------------------------------------- PPO
def make_iteration(env, cfg):
    N, U = cfg.envs, cfg.unroll
    v_step = jax.vmap(env.step)

    def heads(params, obs):
        return P.mlp(params["actor"], obs, jnp), P.mlp(params["critic"], obs, jnp)[..., 0]

    def loss(params, b):
        mu, val = heads(params, b["obs"])
        ratio = jnp.exp(logprob(mu, params["log_std"], b["a"]) - b["lp"])
        adv = (b["adv"] - b["adv"].mean()) / (b["adv"].std() + 1e-8)
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
        vl = 0.5 * ((val - b["ret"]) ** 2).mean()
        ent = jnp.sum(params["log_std"] + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
        return pg + cfg.vf * vl - cfg.ent * ent, dict(pg_loss=pg, v_loss=vl)

    # Rollout and update are compiled separately: as one XLA program the
    # physics ran ~3x slower.
    @jax.jit
    def rollout(params, st, obs, key):
        def env_step(c, _):
            st, obs, key = c
            key, ka, kr = jax.random.split(key, 3)
            mu, val = heads(params, obs)
            a = mu + jnp.exp(params["log_std"]) * jax.random.normal(ka, mu.shape)
            st, obs2, r, term, trunc, obs_end, err = v_step(st, a, jax.random.split(kr, N))
            return (st, obs2, key), dict(obs=obs, a=a, lp=logprob(mu, params["log_std"], a), val=val,
                                         r=r, term=term, trunc=trunc, obs_end=obs_end, err=err)

        (st, obs, key), tr = jax.lax.scan(env_step, (st, obs, key), None, U)
        return st, obs, key, tr

    @jax.jit
    def update(params, opt, tr, key, lr):
        r = tr["r"] * (1 - cfg.gamma)                    # keeps values around 0..1
        v_end = heads(params, tr["obs_end"])[1]
        delta = r + cfg.gamma * v_end * (1 - tr["term"]) - tr["val"]
        done = (tr["term"] | tr["trunc"]).astype(jnp.float32)

        def gae(acc, x):
            acc = x[0] + cfg.gamma * cfg.lam * (1 - x[1]) * acc
            return acc, acc

        _, adv = jax.lax.scan(gae, jnp.zeros(N), (delta, done), reverse=True)
        batch = dict(obs=tr["obs"], a=tr["a"], lp=tr["lp"], adv=adv, ret=adv + tr["val"])
        batch = tmap(lambda x: x.reshape(U * N, *x.shape[2:]), batch)

        def epoch(c, k):
            def minibatch(c, idx):
                params, opt = c
                (_, aux), g = jax.value_and_grad(loss, has_aux=True)(params, tmap(lambda x: x[idx], batch))
                gn = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g)))
                g = tmap(lambda x: x * jnp.minimum(1.0, cfg.max_grad / (gn + 1e-8)), g)
                return adam(params, g, opt, lr), aux

            return jax.lax.scan(minibatch, c, jax.random.permutation(k, U * N).reshape(cfg.minibatches, -1))

        key, ke = jax.random.split(key)
        (params, opt), aux = jax.lax.scan(epoch, (params, opt), jax.random.split(ke, cfg.epochs))
        stats = dict(reward=tr["r"].mean(), err_cm=tr["err"].mean() * 100, fails=tr["term"].sum(),
                     episodes=done.sum(), std=jnp.exp(params["log_std"]).mean(),
                     pg_loss=aux["pg_loss"].mean(), v_loss=aux["v_loss"].mean())
        return params, opt, key, stats

    def iteration(carry, lr):
        params, opt, st, obs, key = carry
        st, obs, key, tr = rollout(params, st, obs, key)
        params, opt, key, stats = update(params, opt, tr, key, lr)
        return (params, opt, st, obs, key), stats

    return iteration


# --------------------------------------------------------------- evaluation
def score(rollout, layers, refs, centers, lens, init=None):
    n = len(refs)
    if init is None:
        init = jnp.tile(jnp.array([[-P.L_POINT, 0.0, 0.0]], jnp.float32), (n, 1))   # tracked point on the path
    poses, cmds = rollout(layers, jnp.asarray(refs), jnp.asarray(centers), jnp.asarray(init, jnp.float32))
    m = metrics(jnp.asarray(refs), jnp.asarray(lens), poses, cmds, eval_offset=jnp.full(n, P.L_POINT),
                w_max=P.W_MAX)
    m = {k: np.asarray(v) for k, v in m.items()}
    w = np.asarray(cmds)[..., 1]
    m["jitter"] = np.array([np.abs(np.diff(w[i, :lens[i]])).mean() for i in range(n)])   # zigzag measure
    return m, np.asarray(poses)


VAL_LATE = (1, 2)          # validation with late data: pose 1 step old, updated every 2nd step
JIT_OK = 0.03              # rad/s per step: Lab 8 / pure pursuit sit at 0.01-0.02; zigzag is 0.1-0.3


def val_score(fresh, late):
    """Checkpoint score (cm, lower is better) for --late training: mean RMS with fresh and late
    data, plus a penalty for turn-command jitter above JIT_OK with late data."""
    return (0.5 * (fresh["rms_err"].mean() + late["rms_err"].mean()) * 100
            + 20 * max(0.0, late["jitter"].mean() - JIT_OK))


def test_report(sim, layers, out, title, base, bounds=(P.DV, P.DW), obs_version=1, imu=True):
    """The RL policy vs Lab 8 and pure pursuit (defaults) on the four shared trajectories
    (same sim, same scoring)."""
    names = list(SHARED)
    batch = Batch([load(n) for n in names])
    refs, lens = batch.refs, batch.lens
    me = CONTROLLER_OF[base]
    runs = {c: run_controller(sim, c, batch) for c in ("lab8", "pp")}
    runs[me] = run_controller(sim, me, batch, layers=layers, bounds=bounds, obs_version=obs_version, imu=imu)
    ms = {c: {k: v[0] for k, v in m.items()} for c, (m, _) in runs.items()}
    poses = {c: p[0] for c, (_, p) in runs.items()}
    label = {"lab8": "Lab 8 (k=1, l=0.10)", "pp": f"pure pursuit (tau={P.PP_TAU}, kv={P.PP_KV})", me: LABEL[me]}
    rows = []
    for j, n in enumerate(names):
        for ctrl, m in ms.items():
            rows.append(dict(trajectory=n, controller=label[ctrl], rms_cm=float(m["rms_err"][j] * 100),
                             max_cm=float(m["max_err"][j] * 100), final_cm=float(m["final_err"][j] * 100),
                             contour_cm=float(m["contour_rms"][j] * 100), saturated_pct=float(m["sat_frac"][j] * 100)))
    lines = [f"# {title}", "",
             "Error of the point 0.10 m ahead of the robot vs the reference (cm), MuJoCo Burger, "
             "v clipped at 0.22 m/s, w at 2.0 rad/s for both. The RL policy never saw these trajectories.", "",
             "| trajectory | controller | RMS err | max err | final err | shape (contour) err | at v/w limit % |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['trajectory']} | {r['controller']} | {r['rms_cm']:.2f} | {r['max_cm']:.2f} | {r['final_cm']:.2f} | "
              f"{r['contour_cm']:.2f} | {r['saturated_pct']:.1f} |" for r in rows]
    lines += ["", "Average RMS: " + ", ".join(f"{label[c]} {m['rms_err'].mean() * 100:.2f} cm" for c, m in ms.items()), ""]
    (out / "eval.md").write_text("\n".join(lines))
    (out / "eval.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.6))
    for j, (ax, n) in enumerate(zip(axes, names)):
        L = lens[j]
        ax.plot(refs[j, :L, 0], refs[j, :L, 1], "k--", lw=1.2, label="reference")
        for (ctrl, pose), col in zip(poses.items(), ("C0", "C2", "C3")):
            pose = pose[j, :L]
            pt = pose[:, :2] + P.L_POINT * np.stack([np.cos(pose[:, 2]), np.sin(pose[:, 2])], 1)
            ax.plot(pt[:, 0], pt[:, 1], col, lw=1.2, label=LABEL[ctrl])
        ax.set_title(n + ": RMS " + " / ".join(f"{m['rms_err'][j] * 100:.2f}" for m in ms.values()) + " cm",
                     fontsize=9)
        ax.set_aspect("equal", "datalim"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{title}: point 0.10 m ahead of the robot")
    fig.tight_layout()
    fig.savefig(out / "paths.png", dpi=100)
    return rows


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=float, default=50e6, help="total simulated control steps")
    ap.add_argument("--envs", type=int, default=2048, help="robots simulated in parallel")
    ap.add_argument("--unroll", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=1e-3)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--max-grad", type=float, default=0.5)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--val-every", type=int, default=25, help="iterations between validation runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", choices=P.BASES, default="none",
                    help="none = pure RL; lab8 / pp = bounded residual on Lab 8 / pure pursuit")
    ap.add_argument("--dv", type=float, default=P.DV, help="residual: largest correction on v (m/s)")
    ap.add_argument("--dw", type=float, default=P.DW, help="residual: largest correction on w (rad/s)")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="penalty weight on the network output changing between steps (0 = off)")
    ap.add_argument("--data", choices=("old", "new"), default="new",
                    help="new: tb3sim/dataset.py (10 families x 200, smooth + sharp-corner x(t), y(t), random "
                         "speed limits); old: rl.make_bank (5 families x 200)")
    ap.add_argument("--no-test", action="store_true", help="skip the final test on the shared trajectories")
    ap.add_argument("--late", action="store_true",
                    help="train with late position data (rl.LATE: 0-100 ms old, sometimes not updated); "
                         "the best checkpoint is then picked on fresh + late validation and turn jitter")
    ap.add_argument("--name", help="run name (default pure_ppo, residual_lab8, residual_pp; with a tag: lab8_<tag>, ...)")
    ap.add_argument("--tag", help="policy name tag: policies/rl_<base>_<tag>.npz (default: none flat, "
                                  "'terrain' / 'terrain_noimu' with --terrain)")
    ap.add_argument("--terrain", action="store_true", help="train on the height-map world (observation version 2)")
    ap.add_argument("--no-imu", action="store_true", help="with --terrain: zero the IMU part of the observation")
    ap.add_argument("--dr", action="store_true", help="domain randomization (motor, latency, friction, mass, IMU bias)")
    ap.add_argument("--motor", choices=["servo", "pi"], help="motor model (default: servo flat, pi with --terrain)")
    ap.add_argument("--publish", action="store_true",
                    help="copy policy to policies/<policy name>.npz (never overwrites) and eval to results/")
    ap.add_argument("--eval-only", help="skip training; test this policy .npz")
    cfg = ap.parse_args()
    if cfg.eval_only:
        d = np.load(cfg.eval_only)
        cfg.base = P.base_of(cfg.eval_only)
        cfg.terrain = P.obs_version(cfg.eval_only) == 2
        cfg.no_imu = not bool(d["imu"]) if "imu" in d else False
        cfg.motor = cfg.motor or (str(d["motor"]) if "motor" in d else None)
    imu = not cfg.no_imu
    ver = 2 if cfg.terrain else 1
    me = CONTROLLER_OF[cfg.base]
    if cfg.tag is None and cfg.terrain:
        cfg.tag = "terrain" if imu else "terrain_noimu"
    policy_name = policy_name_of(cfg.base, cfg.tag)
    if cfg.publish and (ROOT / "policies" / f"{policy_name}.npz").exists():
        raise SystemExit(f"policies/{policy_name}.npz exists; pick a new --tag (policies are never overwritten)")
    cfg.name = cfg.name or (("pure_ppo" if cfg.base == "none" else f"residual_{cfg.base}") if not cfg.tag
                            else policy_name[3:].replace("pure_", ""))
    cfg.motor = cfg.motor or ("pi" if cfg.terrain else "servo")

    out = ROOT / "runs" / "rl" / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    if cfg.eval_only:
        sim = MjxBurger(motor=cfg.motor)
        test_report(sim, [tuple(map(jnp.asarray, wb)) for wb in P.load(cfg.eval_only)], out,
                    f"{LABEL[me]} vs Lab 8 and pure pursuit", cfg.base, P.bounds(cfg.eval_only), ver, imu)
        return
    sim = MjxBurger(motor=cfg.motor)
    (out / "config.json").write_text(json.dumps(vars(cfg), indent=1))

    t0 = time.time()
    pp = cfg.base == "pp"
    if cfg.data == "new":
        # train: 200 per family; validation (picks the best checkpoint): 2 per family, other seed
        refs, lens, *c = dataset.make_bank(200, seed=2000, centers=pp)
        v_refs, v_lens = dataset.make_bank(2, seed=9000, t_max=45.0)[:2]
        centers = c[0] if pp else None
    else:
        refs, lens = make_bank()
        # validation: other random paths, at most 45 s each (a sequential rollout is slow)
        v_refs, v_lens = make_bank(n_per_family=4, seed=5000, t_max=45.0)
        centers = center_refs(refs, lens) if pp else None
    world = terrain.make_world(0) if cfg.terrain else None
    v_init = None
    if world is not None:                       # validation paths placed on the training world, flat starts
        rng = np.random.default_rng(5000)
        placed = [terrain.place_path(r, world, rng) for r in v_refs]
        v_refs = np.stack([p[0] for p in placed]).astype(np.float32)
        v_init = np.stack([p[1] for p in placed]).astype(np.float32)
        print(f"validation paths: {np.mean([p[2] for p in placed]) * 100:.0f} % of the path over terrain", flush=True)
    v_centers = center_refs(v_refs, v_lens) if pp else v_refs   # placed paths: same frame as v_refs
    if pp:
        print(f"center references for pure pursuit: {time.time() - t0:.0f} s", flush=True)
    train_sim = MjxBurger(solver_iterations=4, motor=cfg.motor, world=world, dr=cfg.dr)
    bounds = (cfg.dv, cfg.dw)
    val_rollout = make_policy_rollout(train_sim, v_refs.shape[1], cfg.base, bounds, obs_version=ver, imu=imu)
    val_late = (make_policy_rollout(train_sim, v_refs.shape[1], cfg.base, bounds, late=VAL_LATE,
                                    obs_version=ver, imu=imu) if cfg.late else None)
    env = TrackEnv(train_sim, refs, lens, cfg.base, centers, world=world, obs_version=ver, imu=imu,
                   bounds=bounds, smooth=cfg.smooth, late=LATE if cfg.late else None)
    print(f"{LABEL[me]}: training bank {len(refs)} trajectories; validation: {len(v_refs)}; "
          f"{cfg.envs} robots in parallel; terrain {cfg.terrain}, IMU {imu}, DR {cfg.dr}, motor {cfg.motor}",
          flush=True)

    key = jax.random.PRNGKey(cfg.seed)
    key, ka, kc, ke = jax.random.split(key, 4)
    h = cfg.hidden
    n_obs = P.obs_dim(cfg.base, ver)
    params = dict(actor=init_mlp(ka, [n_obs, h, h, 2], 0.01), critic=init_mlp(kc, [n_obs, h, h, 1], 1.0),
                  log_std=jnp.full(2, -0.7))
    opt = dict(m=tmap(jnp.zeros_like, params), v=tmap(jnp.zeros_like, params), t=jnp.zeros((), jnp.int32))
    st = jax.vmap(env.reset)(jax.random.split(ke, cfg.envs))
    obs = jax.vmap(env.obs)(st)
    iteration = make_iteration(env, cfg)

    per_iter = cfg.envs * cfg.unroll
    n_iter = int(cfg.steps // per_iter)
    carry = (params, opt, st, obs, key)
    best, best_layers, log = np.inf, None, []
    t0 = time.time()
    for it in range(1, n_iter + 1):
        lr = cfg.lr * (1 - (it - 1) / n_iter)
        carry, stats = iteration(carry, lr)
        row = dict(iter=it, steps=it * per_iter, time_s=time.time() - t0, **{k: float(v) for k, v in stats.items()})
        if it % cfg.val_every == 0 or it == n_iter:
            m, _ = score(val_rollout, carry[0]["actor"], v_refs, v_centers, v_lens, v_init)
            row["val_rms_cm"] = float(m["rms_err"].mean() * 100)
            row["val_score"] = row["val_rms_cm"]
            if cfg.late:
                ml, _ = score(val_late, carry[0]["actor"], v_refs, v_centers, v_lens, v_init)
                row["val_late_rms_cm"] = float(ml["rms_err"].mean() * 100)
                row["val_late_jitter"] = float(ml["jitter"].mean())
                row["val_score"] = val_score(m, ml)
            if row["val_score"] < best:
                best, best_layers = row["val_score"], tmap(np.asarray, carry[0]["actor"])
                P.save(out / "policy.npz", best_layers, base=cfg.base, dv=cfg.dv, dw=cfg.dw, obs_version=ver,
                       smooth=cfg.smooth, late=cfg.late, data=cfg.data, steps=row["steps"],
                       val_rms_cm=row["val_rms_cm"], val_score=best, imu=int(imu), terrain=int(cfg.terrain),
                       dr=int(cfg.dr), motor=cfg.motor)
        log.append(row)
        if it == 1 or it % 10 == 0 or "val_rms_cm" in row:
            val = f" | val RMS {row['val_rms_cm']:.2f} cm (best {best:.2f})" if "val_rms_cm" in row else ""
            if "val_late_rms_cm" in row:
                val = (f" | val fresh {row['val_rms_cm']:.2f} cm, late {row['val_late_rms_cm']:.2f} cm, "
                       f"late jitter {row['val_late_jitter']:.3f} -> score {row['val_score']:.3f} (best {best:.3f})")
            print(f"it {it:4d}/{n_iter} {row['steps'] / 1e6:6.1f}M steps {row['time_s']:6.0f} s "
                  f"{row['steps'] / max(row['time_s'], 1e-9) / 1e3:5.0f}k steps/s | reward {row['reward']:.3f} "
                  f"err {row['err_cm']:5.2f} cm fails {row['fails']:.0f} std {row['std']:.3f}{val}", flush=True)
    keys = sorted({k for r in log for k in r}, key=lambda k: list(log[-1]).index(k) if k in log[-1] else 99)
    with open(out / "log.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in log:
            f.write(",".join(f"{r.get(k, '')}" for k in keys) + "\n")
    print(f"training done in {(time.time() - t0) / 60:.1f} min; best validation "
          f"{'score' if cfg.late else 'RMS'} {best:.3f}{'' if cfg.late else ' cm'}", flush=True)
    if cfg.no_test:
        return

    title = f"{LABEL[me]} (PPO) vs Lab 8 and pure pursuit" + (" (terrain-trained, flat test)" if cfg.terrain else "")
    test_report(sim, tmap(jnp.asarray, best_layers), out, title, cfg.base, bounds, ver, imu)
    if cfg.publish:
        (ROOT / "policies").mkdir(exist_ok=True)
        (ROOT / "results").mkdir(exist_ok=True)
        shutil.copy(out / "policy.npz", ROOT / "policies" / f"{policy_name}.npz")
        shutil.copy(out / "eval.md", ROOT / "results" / f"{policy_name}_eval.md")
        shutil.copy(out / "paths.png", ROOT / "results" / f"{policy_name}_paths.png")
        shutil.copy(out / "log.csv", ROOT / "results" / f"{policy_name}_training_log.csv")
        print(f"published to policies/{policy_name}.npz and results/{policy_name}_*", flush=True)


if __name__ == "__main__":
    main()
