"""Batched closed-loop rollouts of a controller on the Burger.

Two simulators share one interface (init / pose / step):
    MjxBurger  MuJoCo MJX physics: wheel contacts, motor servo lag, saturation.
    Unicycle   Ideal kinematic unicycle (handout eq. 11-13) with the same wheel
               speed saturation. Very fast; useful as a sanity check.

rollout() runs thousands of (trajectory, controller-params) pairs in parallel
on the GPU and returns the robot pose and command at every control step.
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

WHEEL_R = 0.033
HALF_TRACK = 0.08
WHEEL_MAX = 6.9          # rad/s, matches burger.xml ctrlrange
DT_CTRL = 0.05           # 20 Hz control
XML = Path(__file__).with_name("burger.xml")


def cmd_to_wheels(v, w):
    return jnp.stack([(v - w * HALF_TRACK) / WHEEL_R, (v + w * HALF_TRACK) / WHEEL_R])


def wheels_to_cmd(wl, wr):
    return WHEEL_R * (wl + wr) / 2, WHEEL_R * (wr - wl) / (2 * HALF_TRACK)


def yaw_from_quat(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return jnp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class MjxBurger:
    name = "mjx"

    def __init__(self, xml=XML, dt_ctrl=DT_CTRL, solver_iterations=None):
        """solver_iterations: cap on the contact solver's iterations (default
        100). In a batch every robot waits for the slowest to converge, so
        training uses 4: same motion to 0.1 mm, ~2x faster."""
        self.mj_model = mujoco.MjModel.from_xml_path(str(xml))
        if solver_iterations:
            self.mj_model.opt.iterations = solver_iterations
            self.mj_model.opt.ls_iterations = 2 * solver_iterations
        self.n_sub = int(round(dt_ctrl / self.mj_model.opt.timestep))
        self.model = mjx.put_model(self.mj_model)
        self.d0 = mjx.make_data(self.model)

    def init(self, pose=jnp.zeros(3)):
        q = self.d0.qpos
        q = q.at[0].set(pose[0]).at[1].set(pose[1])
        q = q.at[3].set(jnp.cos(pose[2] / 2)).at[6].set(jnp.sin(pose[2] / 2))
        return self.d0.replace(qpos=q)

    def pose(self, d):
        return jnp.stack([d.qpos[0], d.qpos[1], yaw_from_quat(d.qpos[3:7])])

    def step(self, d, v, w):
        d = d.replace(ctrl=cmd_to_wheels(v, w))
        return jax.lax.fori_loop(0, self.n_sub, lambda _, dd: mjx.step(self.model, dd), d)


class Unicycle:
    name = "kinematic"

    def __init__(self, dt_ctrl=DT_CTRL, wheel_max=WHEEL_MAX):
        self.dt = dt_ctrl
        self.wheel_max = wheel_max
        if wheel_max != WHEEL_MAX:
            self.name = f"kinematic_wheelmax{wheel_max:g}"

    def init(self, pose=jnp.zeros(3)):
        return jnp.asarray(pose, jnp.float32)

    def pose(self, s):
        return s

    def step(self, s, v, w):
        wl, wr = jnp.clip(cmd_to_wheels(v, w), -self.wheel_max, self.wheel_max)
        v, w = wheels_to_cmd(wl, wr)
        th_mid = s[2] + 0.5 * w * self.dt
        return s + self.dt * jnp.stack([v * jnp.cos(th_mid), v * jnp.sin(th_mid), w])


def make_rollout(sim, controller):
    """Returns jitted f(refs [N,T,6], params [N,P], init_poses [N,3])
    -> (poses [N,T,3], cmds [N,T,2])."""

    def run_one(ref, p, init_pose):
        def body(state, r):
            pose = sim.pose(state)
            v, w = controller(pose, r, p)
            return sim.step(state, v, w), (pose, jnp.stack([v, w]))

        _, (poses, cmds) = jax.lax.scan(body, sim.init(init_pose), ref)
        return poses, cmds

    return jax.jit(jax.vmap(run_one))


def metrics(refs, lengths, poses, cmds, eval_offset=None, w_max=2.0, path_stride=1):
    """Per-trajectory tracking metrics (all in meters / SI units).

    The tracked point is the robot center, or the point eval_offset[i] meters
    ahead of it (for controllers whose design goal is an offset point).

    rms_err, max_err  distance between the tracked point and the reference at
                      the same time, over the active part of the trajectory
    final_err         distance to the goal at the end of the horizon
    contour_rms       distance to the nearest point of the reference path
                      (shape error, ignores being early or late)
    sat_frac          fraction of steps where v or w hit the Burger limits
    """
    T = refs.shape[1]
    if eval_offset is not None:
        th = poses[..., 2]
        pt = poses[..., :2] + eval_offset[:, None, None] * jnp.stack([jnp.cos(th), jnp.sin(th)], -1)
        poses = jnp.concatenate([pt, poses[..., 2:]], -1)
    active = jnp.arange(T)[None, :] < lengths[:, None]
    err = jnp.linalg.norm(poses[..., :2] - refs[..., :2], axis=-1)
    n = jnp.maximum(active.sum(1), 1)
    rms = jnp.sqrt(jnp.where(active, err ** 2, 0).sum(1) / n)
    mx = jnp.where(active, err, 0).max(1)
    final = err[:, -1]

    def contour(args):
        ref, pose, act = args
        pts = ref[::path_stride, :2]
        d = jnp.linalg.norm(pose[:, None, :2] - pts[None], axis=-1).min(1)
        return jnp.sqrt(jnp.where(act, d ** 2, 0).sum() / jnp.maximum(act.sum(), 1))

    contour_rms = jax.lax.map(contour, (refs, poses, active))
    sat = (jnp.abs(cmds[..., 0]) >= 0.2199) | (jnp.abs(cmds[..., 1]) >= w_max - 1e-4)
    sat_frac = jnp.where(active, sat, 0).sum(1) / n
    return dict(rms_err=rms, max_err=mx, final_err=final, contour_rms=contour_rms, sat_frac=sat_frac)
