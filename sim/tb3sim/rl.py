"""Reinforcement-learning environment for RL trajectory tracking (MJX, GPU):
pure RL (base 'none') or a bounded residual on Lab 8 / pure pursuit (base
'lab8' / 'pp', RLPP-style). See ros2_ws/.../rl_policy.py for the three kinds.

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
with a small penalty for jerky commands. Same reward for all three kinds.

Terrain (world = terrain.World): each episode puts its path on the height map
with a random rotation, and the robot always starts on flat floor close to the
terrain (start_candidates), so the path usually runs over it. The episode also
ends if the robot tips over or scrapes its base plate. The policy only feels
the terrain through the IMU (observation version 2), never sees the map.
Residual policies work the same way: their base controller (Lab 8 or pure
pursuit, no IMU) follows the rotated path, the residual sees the IMU.
"""
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .controllers import PP_STEPS, PPC, base_command
from .sim import DT_CTRL
from .terrain import start_candidates, transform_ref
from .trajectories import (DEFAULT_LIMITS, ROOT, _normalize, make_batch, resample,
                           time_parameterize)

sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "tb3_tracking"))
from tb3_tracking import rl_policy as P          # noqa: E402  (shared with the ROS node)

assert P.DT == DT_CTRL
HORIZON = 200            # steps per episode (10 s)
FAIL_DIST = 0.5          # m: episode ends if the tracked point is this far off
SETTLE = 3.0             # s simulated after the reference ends (as in benchmark_lab8.py)
AHEAD = jnp.array(P.LOOKAHEAD)
assert PP_STEPS <= max(P.LOOKAHEAD), "pure pursuit lookahead must fit in the padded tables"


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


def center_refs(refs, lens):
    """Center references (what pure pursuit follows) for padded point references [N, T, 6]."""
    return PPC.center_reference(refs, P.L_POINT, DT_CTRL, lens).astype(np.float32)


def tracked_point(pose):
    return pose[:2] + P.L_POINT * jnp.stack([jnp.cos(pose[2]), jnp.sin(pose[2])])


# ------------------------------------------------------------------ environment
LATE = dict(max_delay=2, hold=0.5, fresh=0.25, jitter=0.3)   # default for --late training


class TrackEnv:
    """Batched with jax.vmap over states. State is a dict of arrays.

    world        terrain.World the sim was built with (None = flat floor)
    obs_version  1 = original observation, 2 = adds IMU gravity + odom (v, w)
    imu          False: version-2 observation with the IMU part zeroed (ablation)

    Late position data (late=LATE): what the robot SEES (the pose given to the base
    controller and to the policy) is old, like odometry on a ROS loop; the reward and the
    tracking error always use the TRUE pose. Per episode: with probability `fresh` it sees
    the true pose every step; otherwise a delay of 0..max_delay steps (0-100 ms), +1 step
    at random (`jitter`) each step, and with a per-episode probability up to `hold` the
    seen pose is not updated at all that step (odometry slower than the control loop,
    Gazebo's repeated ticks)."""

    def __init__(self, sim, refs, lens, base="none", centers=None, world=None, obs_version=1, imu=True,
                 bounds=(P.DV, P.DW), smooth=0.0, late=None):
        """bounds = (dv, dw), the largest residual correction; smooth = penalty weight on the
        network's output changing between steps (|a_t - a_(t-1)|^2, a in [-1, 1])."""
        assert base in P.BASES
        self.sim = sim
        self.base = base
        self.dv, self.dw = bounds
        self.smooth = smooth
        self.late = late
        self.K = (late["max_delay"] if late else 0) + 2      # true poses kept: now, 1, 2, ... steps ago
        self.refs = jnp.asarray(refs)
        self.lens = jnp.asarray(lens)
        self.T = refs.shape[1]
        if base == "pp":
            self.centers = jnp.asarray(center_refs(refs, lens) if centers is None else centers)
        else:
            self.centers = self.refs                      # unused
        self.world, self.obs_version, self.imu = world, obs_version, imu
        if world is not None:
            self.cand = jnp.asarray(start_candidates(world), jnp.float32)

    def base_cmd(self, s):
        t = s["t"]                                             # base controller sees the SEEN pose
        return base_command(self.base, s["seen"], self.rows(s, t), self.rows(s, t, True),
                            self.rows(s, t + PP_STEPS, True))

    def reset(self, key):
        kb, kt, ks, kp, kh, kc, kr, kd, kf, kl, ko = jax.random.split(key, 11)
        b = jax.random.randint(kb, (), 0, self.refs.shape[0])
        from_start = jax.random.uniform(ks) < 0.25            # like a real run: start of the path, no error
        t = jnp.where(from_start, 0, jax.random.randint(kt, (), 0, self.lens[b]))
        r = self.refs[b, t]
        noise_p = jnp.where(from_start, 0.0, 0.03 * jax.random.normal(kp, (2,)))
        if self.world is None:
            phi, off = jnp.float32(0.0), jnp.zeros(2)
            th = r[4] + jnp.where(from_start, 0.0, 0.25 * jax.random.normal(kh))
            center = r[:2] + noise_p - P.L_POINT * jnp.stack([jnp.cos(th), jnp.sin(th)])
        else:                                                  # start on flat floor, path rotated at random
            center = self.cand[jax.random.randint(kc, (), 0, self.cand.shape[0])]
            phi = jax.random.uniform(kr, (), jnp.float32, -jnp.pi, jnp.pi)
            th = r[4] + phi + jnp.where(from_start, 0.0, 0.25 * jax.random.normal(kh))
            pt = center + P.L_POINT * jnp.stack([jnp.cos(th), jnp.sin(th)])
            off = pt - noise_p - transform_ref(r[None], phi, jnp.zeros(2), xp=jnp)[0, :2]
        d = self.sim.init(jnp.stack([center[0], center[1], th]), kd)
        pose = self.sim.pose(d)
        if self.late:
            fresh = jax.random.uniform(kf) < self.late["fresh"]
            delay = jnp.where(fresh, 0, jax.random.randint(kl, (), 0, self.late["max_delay"] + 1))
            hold = jnp.where(fresh, 0.0, jax.random.uniform(ko, (), jnp.float32, 0.0, self.late["hold"]))
        else:
            fresh, delay, hold = jnp.bool_(True), jnp.int32(0), jnp.float32(0.0)
        return dict(d=d, b=b, t=t, prev=jnp.zeros(2), prev_a=jnp.zeros(2), n=jnp.zeros((), jnp.int32),
                    phi=phi, off=off, hist=jnp.tile(pose, (self.K, 1)), seen=pose,
                    fresh=fresh, delay=delay, hold=hold)

    def rows(self, s, idx, center=False):
        """Reference rows at step(s) idx (held at the last row), in the world frame;
        center=True: the center reference pure pursuit follows."""
        tab = self.centers if center else self.refs
        return transform_ref(tab[s["b"], jnp.minimum(idx, self.T - 1)], s["phi"], s["off"], xp=jnp)

    def obs(self, s, key=None):
        rows = self.rows(s, s["t"] + AHEAD)
        if self.obs_version == 1:
            return P.observe(s["seen"], rows, s["prev"], xp=jnp, base_cmd=self.base_cmd(s))
        se = self.sim.sensors(s["d"], key)
        grav = se["grav_b"] if self.imu else jnp.zeros(3)
        return P.observe(s["seen"], rows, s["prev"], xp=jnp, base_cmd=self.base_cmd(s), grav=grav, vel=se["vel"])

    def see(self, s, pose, key):
        """Pose history with the new true pose, and the pose the robot sees next step."""
        hist = jnp.concatenate([pose[None], s["hist"][:-1]])
        if not self.late:
            return hist, pose
        kj, kh = jax.random.split(key)
        lag = jnp.clip(s["delay"] + ((jax.random.uniform(kj) < self.late["jitter"]) & ~s["fresh"]), 0, self.K - 1)
        held = jax.random.uniform(kh) < s["hold"]
        return hist, jnp.where(held, s["seen"], hist[lag])

    def step(self, s, a_raw, key):
        """Returns new state (auto-reset when done), its obs, reward, terminated,
        truncated, obs before the reset (for bootstrapping), tracking error."""
        key, k1, k2, k_see = jax.random.split(key, 4)
        v, w = P.command(a_raw, self.base_cmd(s), xp=jnp, dv=self.dv, dw=self.dw)
        d = self.sim.step(s["d"], v, w)
        cmd = jnp.stack([v / P.V_MAX, w / P.W_MAX])         # pure RL: = clipped action
        a = jnp.clip(a_raw, -1.0, 1.0)                      # residual: the correction / its bound
        t = s["t"] + 1
        pose = self.sim.pose(d)                              # true pose: what the reward is scored on
        err = jnp.linalg.norm(tracked_point(pose) - self.rows(s, t)[:2])
        reward = (0.5 * jnp.exp(-err / 0.05) + 0.5 * jnp.exp(-err / 0.01) - 0.02 * jnp.sum((cmd - s["prev"]) ** 2)
                  - self.smooth * jnp.sum((a - s["prev_a"]) ** 2))
        hist, seen = self.see(s, pose, k_see)
        s2 = dict(s, d=d, t=t, prev=cmd, prev_a=a, n=s["n"] + 1, hist=hist, seen=seen)
        term = err > FAIL_DIST
        if self.world is not None:
            ev = self.sim.events(d)
            term = term | ev["tipped"] | ev["scrape"]
        trunc = (s2["n"] >= HORIZON) & ~term
        obs_end = self.obs(s2, k1)
        s3 = jax.tree_util.tree_map(lambda x, y: jnp.where(term | trunc, x, y), self.reset(key), s2)
        return s3, self.obs(s3, k2), reward, term, trunc, obs_end, err


# --------------------------------------------------------------- evaluation
def make_policy_rollout(sim, T, base="none", bounds=(P.DV, P.DW), late=None, obs_version=1, imu=True,
                        noise_seed=0):
    """Returns f(actor_layers, refs [N,T,6] padded (world frame), centers [N,T,6],
    init_poses [N,3]) -> (poses [N,T,3], cmds [N,T,2]), same convention as
    sim.make_rollout, so sim.metrics scores it the same way as Lab 8 (poses are the
    TRUE poses). centers (center_refs, same frame as refs) are only read for base 'pp';
    pass refs for the others. bounds = (dv, dw) of the residual (stored in its file).
    late = (delay, every): the controller sees the pose of `delay` steps ago, updated
    only every `every` steps (None: the true pose every step).
    Version-2 policies get the IMU (with noise, fixed seed) and odom (v, w) every step."""
    delay, every = late or (0, 1)

    def run_one(layers, ref, cen, init_pose, key):
        def body(c, t):
            d, prev, hist, seen = c
            pose = sim.pose(d)
            hist = jnp.concatenate([pose[None], hist[:-1]])
            seen = jnp.where(t % every == 0, hist[delay], seen)
            bc = base_command(base, seen, ref[jnp.minimum(t, T - 1)], cen[jnp.minimum(t, T - 1)],
                              cen[jnp.minimum(t + PP_STEPS, T - 1)])
            rows = ref[jnp.minimum(t + AHEAD, T - 1)]
            if obs_version == 1:
                ob = P.observe(seen, rows, prev, xp=jnp, base_cmd=bc)
            else:
                se = sim.sensors(d, jax.random.fold_in(key, t))
                grav = se["grav_b"] if imu else jnp.zeros(3)
                ob = P.observe(seen, rows, prev, xp=jnp, base_cmd=bc, grav=grav, vel=se["vel"])
            v, w = P.command(P.mlp(layers, ob, xp=jnp), bc, xp=jnp, dv=bounds[0], dw=bounds[1])
            return (sim.step(d, v, w), jnp.stack([v / P.V_MAX, w / P.W_MAX]), hist, seen), (pose, jnp.stack([v, w]))

        d0 = sim.init(init_pose)
        p0 = sim.pose(d0)
        c0 = (d0, jnp.zeros(2), jnp.tile(p0, (delay + 1, 1)), p0)
        _, (poses, cmds) = jax.lax.scan(body, c0, jnp.arange(T))
        return poses, cmds

    f = jax.jit(jax.vmap(run_one, in_axes=(None, 0, 0, 0, 0)))

    def rollout(layers, refs, centers, init_poses):
        keys = jax.random.split(jax.random.PRNGKey(noise_seed), refs.shape[0])
        return f(layers, refs, centers, init_poses, keys)

    return rollout
