"""Reinforcement-learning environment for pure-RL trajectory tracking (MJX, GPU).

Training trajectories: a bank of randomly generated paths (random figure-8s,
random waypoint routes with wide and tight corners, random sine waves, random
spirals). The four shared trajectories (eight, star, sine, spiral) are never
in the bank: they are the test set.

Episode: pick a random trajectory and a random moment in it, put the robot
near the reference there (sometimes exactly at the start, like a real run),
and let the policy drive for up to HORIZON steps (10 s). Ends early if the
tracked point gets more than 0.5 m off.

Reward per step (between 0 and 1): high when the tracked point (0.10 m ahead
of the center, the same point Lab 8 is scored on) sits on the reference,
with a small penalty for jerky commands.
"""
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .sim import DT_CTRL
from .trajectories import (DEFAULT_LIMITS, ROOT, _normalize, make_batch, resample,
                           time_parameterize)

sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "tb3_tracking"))
from tb3_tracking import rl_policy as P          # noqa: E402  (shared with the ROS node)

assert P.DT == DT_CTRL
HORIZON = 200            # steps per episode (10 s)
FAIL_DIST = 0.5          # m: episode ends if the tracked point is this far off
SETTLE = 3.0             # s simulated after the reference ends (as in benchmark_lab8.py)
AHEAD = jnp.array(P.LOOKAHEAD)


# ---------------------------------------------------------------- training bank
def _random_sine(rng):
    length, period, amp = rng.uniform(1.5, 3.0), rng.uniform(0.5, 1.2), rng.uniform(0.1, 0.4)
    x = np.linspace(0.0, length, 3000)
    a = amp * (x / length if rng.random() < 0.5 else np.ones_like(x))   # growing or constant
    return np.stack([x, rng.choice([-1, 1]) * a * np.sin(2 * np.pi * x / period)], 1)


def _random_spiral(rng):
    b, r0, r1 = rng.uniform(0.1, 0.25), rng.uniform(0.08, 0.2), rng.uniform(0.6, 1.2)
    phi = np.linspace(0.0, np.log(r1 / r0) / b, 4000)
    r = r0 * np.exp(b * phi)
    p = np.stack([r * np.cos(phi), rng.choice([-1, 1]) * r * np.sin(phi)], 1)
    return p[::-1] if rng.random() < 0.5 else p                          # outward or inward


def make_bank(n_per_family=200, seed=1000, t_max=120.0, cache_dir=ROOT / "runs" / "rl"):
    """Random training trajectories, padded to one length (hold last point, zero velocity).
    Returns refs [N, T, 6] float32, lengths [N]. Cached in runs/rl/."""
    cache = Path(cache_dir) / f"bank_{n_per_family}_{seed}_{t_max:g}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["refs"], d["lens"]
    t0 = time.time()
    trajs = []
    for i, fam in enumerate(("figure8", "random", "tight")):
        refs, lens = make_batch(fam, n_per_family, DT_CTRL, t_max, seed=seed + i)
        trajs += [r[:n] for r, n in zip(refs, lens)]
    rng = np.random.default_rng(seed + 10)
    for shape in (_random_sine, _random_spiral):
        for _ in range(n_per_family):
            path = _normalize(resample(shape(rng), 0.002))
            trajs.append(time_parameterize(path, DT_CTRL, **DEFAULT_LIMITS))
    lens = np.array([len(t) for t in trajs])
    T = lens.max() + int(SETTLE / DT_CTRL) + max(P.LOOKAHEAD)
    refs = np.zeros((len(trajs), T, 6), np.float32)
    for i, t in enumerate(trajs):
        refs[i] = pad(t, T)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, refs=refs, lens=lens)
    print(f"made {len(trajs)} training trajectories in {time.time() - t0:.0f} s", flush=True)
    return refs, lens


def pad(traj, T):
    out = np.zeros((T, 6), np.float32)
    out[:len(traj)] = traj
    out[len(traj):, :2] = traj[-1, :2]
    out[len(traj):, 4] = traj[-1, 4]
    return out


def tracked_point(pose):
    return pose[:2] + P.L_POINT * jnp.stack([jnp.cos(pose[2]), jnp.sin(pose[2])])


# ------------------------------------------------------------------ environment
class TrackEnv:
    """Batched with jax.vmap over states. State is a dict of arrays."""

    def __init__(self, sim, refs, lens):
        self.sim = sim
        self.refs = jnp.asarray(refs)
        self.lens = jnp.asarray(lens)
        self.T = refs.shape[1]

    def reset(self, key):
        kb, kt, ks, kp, kh = jax.random.split(key, 5)
        b = jax.random.randint(kb, (), 0, self.refs.shape[0])
        from_start = jax.random.uniform(ks) < 0.25            # like a real run: start of the path, no error
        t = jnp.where(from_start, 0, jax.random.randint(kt, (), 0, self.lens[b]))
        r = self.refs[b, t]
        th = r[4] + jnp.where(from_start, 0.0, 0.25 * jax.random.normal(kh))
        pt = r[:2] + jnp.where(from_start, 0.0, 0.03 * jax.random.normal(kp, (2,)))
        center = pt - P.L_POINT * jnp.stack([jnp.cos(th), jnp.sin(th)])
        d = self.sim.init(jnp.stack([center[0], center[1], th]))
        return dict(d=d, b=b, t=t, prev=jnp.zeros(2), n=jnp.zeros((), jnp.int32))

    def obs(self, s):
        rows = self.refs[s["b"], jnp.minimum(s["t"] + AHEAD, self.T - 1)]
        return P.observe(self.sim.pose(s["d"]), rows, s["prev"], xp=jnp)

    def step(self, s, a_raw, key):
        """Returns new state (auto-reset when done), its obs, reward, terminated,
        truncated, obs before the reset (for bootstrapping), tracking error."""
        a = jnp.clip(a_raw, -1.0, 1.0)
        d = self.sim.step(s["d"], P.V_MAX * a[0], P.W_MAX * a[1])
        t = s["t"] + 1
        err = jnp.linalg.norm(tracked_point(self.sim.pose(d)) - self.refs[s["b"], jnp.minimum(t, self.T - 1), :2])
        reward = 0.5 * jnp.exp(-err / 0.05) + 0.5 * jnp.exp(-err / 0.01) - 0.02 * jnp.sum((a - s["prev"]) ** 2)
        s2 = dict(d=d, b=s["b"], t=t, prev=a, n=s["n"] + 1)
        term = err > FAIL_DIST
        trunc = (s2["n"] >= HORIZON) & ~term
        obs_end = self.obs(s2)
        s3 = jax.tree_util.tree_map(lambda x, y: jnp.where(term | trunc, x, y), self.reset(key), s2)
        return s3, self.obs(s3), reward, term, trunc, obs_end, err


# --------------------------------------------------------------- evaluation
def make_policy_rollout(sim, T):
    """Jitted f(actor_layers, refs [N,T,6] padded, init_poses [N,3]) -> (poses [N,T,3], cmds [N,T,2]),
    same convention as sim.make_rollout, so sim.metrics scores it the same way as Lab 8."""

    def run_one(layers, ref, init_pose):
        def body(c, t):
            d, prev = c
            pose = sim.pose(d)
            ob = P.observe(pose, ref[jnp.minimum(t + AHEAD, T - 1)], prev, xp=jnp)
            a = jnp.clip(P.mlp(layers, ob, xp=jnp), -1.0, 1.0)
            v, w = P.V_MAX * a[0], P.W_MAX * a[1]
            return (sim.step(d, v, w), a), (pose, jnp.stack([v, w]))

        _, (poses, cmds) = jax.lax.scan(body, (sim.init(init_pose), jnp.zeros(2)), jnp.arange(T))
        return poses, cmds

    return jax.jit(jax.vmap(run_one, in_axes=(None, 0, 0)))
