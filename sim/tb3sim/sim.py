"""Batched closed-loop rollouts of a controller on the Burger.

Three simulators share one interface (init / pose / step):
    MjxBurger        MuJoCo MJX physics: wheel contacts, motor servo lag, saturation.
                     Optionally on uneven terrain, with a velocity-PI motor model,
                     IMU sensing and domain randomization (see MjxBurger).
    Unicycle         Ideal kinematic unicycle (handout eq. 11-13) with the same wheel
                     speed saturation. Very fast; useful as a sanity check.
    DelayedUnicycle  Unicycle + command delay + wheel lag: a stand-in for a ROS loop.

rollout() runs thousands of (trajectory, controller-params) pairs in parallel
on the GPU and returns the robot pose and command at every control step.
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

WHEEL_R = 0.033
HALF_TRACK = 0.08
WHEEL_MAX = 6.9          # rad/s, matches burger.xml ctrlrange
DT_CTRL = 0.05           # 20 Hz control
XML = Path(__file__).with_name("burger.xml")

# Underside of the base plate: 8-10 mm above the ground (burger_base.stl). Modeled
# as small spheres (sphere vs height field is cheap in MJX; a box is ~10x slower).
UNDERSIDE = ((-0.06, 0.0), (-0.02, 0.0), (0.025, 0.0), (-0.02, 0.05), (-0.02, -0.05))
UNDERSIDE_CLEARANCE = 0.009
UNDERSIDE_R = 0.01
TIP_COS = float(np.cos(np.radians(35.0)))     # tilt beyond 35 deg = tipped over
LIFT = 0.005                                  # m: caster this far off the ground = the robot rocked forward

# Motor model (mode "pi"): XL430 in velocity mode runs a PI speed loop. Torque
# limit falls linearly with speed (DC motor). Nominal values and the range used
# for domain randomization (uniform in [lo, hi]).
MOTOR_NOMINAL = dict(kp=0.1, ki=1.0, tau_stall=1.4, w_noload=7.5)
DR_RANGES = dict(kp=(0.06, 0.15), ki=(0.5, 2.0), tau_stall=(1.0, 1.5), w_noload=(7.0, 8.2),
                 delay=(0.0, 0.05),           # s, command latency
                 friction=(0.6, 1.2), mass=(0.85, 1.2),
                 com_dx=(-0.005, 0.005),     # m; +-5 mm moves the nose-down tip angle to ~15-21 deg
                 imu_bias=(-0.02, 0.02))      # rad, per axis, fixed per run
IMU_NOISE = 0.003                             # gravity-direction noise (~0.2 deg)


def cmd_to_wheels(v, w):
    return jnp.stack([(v - w * HALF_TRACK) / WHEEL_R, (v + w * HALF_TRACK) / WHEEL_R])


def wheels_to_cmd(wl, wr):
    return WHEEL_R * (wl + wr) / 2, WHEEL_R * (wr - wl) / (2 * HALF_TRACK)


def yaw_from_quat(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return jnp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def gravity_body(q, xp=jnp):
    """Unit gravity direction in the robot frame (x forward, y left, z up), from the
    base quaternion (w, x, y, z). Flat: (0, 0, -1). Nose up: x < 0. Left side up: y < 0."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return -xp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


def build_model(world=None, underside=False):
    """MjModel of the Burger: flat floor (world=None) or a terrain.World height field.
    underside=True adds the base-plate collision spheres (automatic with terrain)."""
    if world is None and not underside:
        return mujoco.MjModel.from_xml_path(str(XML))
    spec = mujoco.MjSpec.from_file(str(XML))
    base = spec.body("base")
    for i, (x, y) in enumerate(UNDERSIDE):
        g = base.add_geom()
        g.name, g.type = f"underside{i}", mujoco.mjtGeom.mjGEOM_SPHERE
        g.size = [UNDERSIDE_R, 0, 0]
        g.pos = [x, y, -WHEEL_R + UNDERSIDE_CLEARANCE + UNDERSIDE_R]
        g.contype, g.conaffinity, g.group, g.mass = 1, 1, 3, 0.0
    if world is not None:
        from .terrain import add_to_spec
        add_to_spec(spec, world)
    return spec.compile()


class MjxBurger:
    """MJX Burger. State is a dict: d (mjx.Data), integ (motor integrators),
    last (wheel targets of the previous control step, for latency), prm (this
    robot's physical parameters). Treat it as opaque; use pose()/sensors().

    motor   "servo": the original velocity servo of burger.xml (P only); flat
            results in results/ were made with it.
            "pi":    velocity-PI speed loop + speed-dependent torque limit (XL430).
    world   terrain.World height map (None = flat floor).
    dr      randomize motor, latency, friction, mass, center of mass and IMU bias
            per robot (init needs a key)."""

    name = "mjx"

    def __init__(self, xml=XML, dt_ctrl=DT_CTRL, solver_iterations=None, motor="servo", world=None,
                 underside=None, dr=False):
        self.motor, self.world, self.dr = motor, world, dr
        underside = (world is not None) if underside is None else underside
        if motor == "servo" and world is None and not underside and not dr:
            self.mj_model = mujoco.MjModel.from_xml_path(str(xml))
        else:
            self.mj_model = build_model(world, underside)
            if motor == "pi":
                for a in ("left", "right"):
                    self.mj_model.actuator(a).gainprm[0] = 1.0     # ctrl = torque (N m)
                    self.mj_model.actuator(a).biasprm[:] = 0.0
                    self.mj_model.actuator(a).ctrlrange[:] = [-2.0, 2.0]
        if solver_iterations:
            self.mj_model.opt.iterations = solver_iterations
            self.mj_model.opt.ls_iterations = 2 * solver_iterations
        m = self.mj_model
        self.n_sub = int(round(dt_ctrl / m.opt.timestep))
        self.h = m.opt.timestep
        self.wheel_dof = jnp.array([m.joint("wheel_left").dofadr[0], m.joint("wheel_right").dofadr[0]])
        self.base_id = m.body("base").id
        self.fric_geoms = jnp.array([m.geom(n).id for n in ("floor", "wheel_left", "wheel_right", "caster")])
        self.under_geoms = jnp.array([m.geom(f"underside{i}").id for i in range(len(UNDERSIDE))]) if underside else None
        self.caster_geom = m.geom("caster").id
        self.caster_r = float(m.geom_size[self.caster_geom, 0])
        self.model = mjx.put_model(m)
        self.d0 = mjx.make_data(self.model)
        if world is not None:
            self.terrain = (jnp.asarray(world.h, jnp.float32), world.res, world.x0, world.y0)

    # ------------------------------------------------------------ parameters
    def nominal_params(self):
        return dict(**{k: jnp.float32(v) for k, v in MOTOR_NOMINAL.items()}, delay=jnp.float32(0.0),
                    friction=jnp.float32(1.0), mass=jnp.float32(1.0), com_dx=jnp.float32(0.0),
                    imu_bias=jnp.zeros(2, jnp.float32))

    def sample_params(self, key):
        p = self.nominal_params()
        ks = jax.random.split(key, len(DR_RANGES))
        for k, (name, (lo, hi)) in zip(ks, DR_RANGES.items()):
            shape = (2,) if name == "imu_bias" else ()
            p[name] = jax.random.uniform(k, shape, jnp.float32, lo, hi)
        return p

    def _model(self, prm):
        """The shared model with this robot's randomized fields swapped in."""
        if not self.dr:
            return self.model
        m = self.model
        return m.replace(
            geom_friction=m.geom_friction.at[self.fric_geoms, 0].multiply(prm["friction"]),
            body_mass=m.body_mass.at[self.base_id].multiply(prm["mass"]),
            body_ipos=m.body_ipos.at[self.base_id, 0].add(prm["com_dx"]))

    # ------------------------------------------------------------ interface
    def init(self, pose=jnp.zeros(3), key=None):
        """Robot at rest at (x, y, yaw) on flat floor."""
        q = self.d0.qpos
        q = q.at[0].set(pose[0]).at[1].set(pose[1])
        q = q.at[3].set(jnp.cos(pose[2] / 2)).at[6].set(jnp.sin(pose[2] / 2))
        prm = self.sample_params(key) if (self.dr and key is not None) else self.nominal_params()
        return dict(d=self.d0.replace(qpos=q), integ=jnp.zeros(2), last=jnp.zeros(2), prm=prm)

    def pose(self, s):
        d = s["d"]
        return jnp.stack([d.qpos[0], d.qpos[1], yaw_from_quat(d.qpos[3:7])])

    def sensors(self, s, key=None):
        """What the robot measures: grav_b (IMU gravity direction, robot frame, (3,)),
        vel (v, w) from the wheel encoders like /odom's twist."""
        d = s["d"]
        g = gravity_body(d.qpos[3:7])
        b = s["prm"]["imu_bias"]                 # small mounting tilt (rad) about y and x
        g = g - g[2] * jnp.stack([b[0], b[1], 0.0])
        if key is not None:
            g = g + IMU_NOISE * jax.random.normal(key, (3,))
        wl, wr = d.qvel[self.wheel_dof[0]], d.qvel[self.wheel_dof[1]]
        return dict(grav_b=g, vel=jnp.stack(wheels_to_cmd(wl, wr)))

    def events(self, s):
        """tipped: tilt > 35 deg (a forward flip onto the nose ends far past that).
        scrape: a base-plate sphere is within 1 mm of the ground (only with terrain).
        lifted: the rear caster is more than LIFT above the ground, i.e. the robot
        rocked forward onto its wheels: the start of a forward tip (diagnostic only)."""
        d = s["d"]
        q = d.qpos[3:7]
        tipped = 1 - 2 * (q[1] ** 2 + q[2] ** 2) < TIP_COS
        scrape = jnp.bool_(False)
        c = d.geom_xpos[self.caster_geom]
        ground = 0.0
        if self.world is not None:
            from .terrain import height_at
            ground = height_at(self.terrain, c[None, :2], xp=jnp)[0]
            if self.under_geoms is not None:
                p = d.geom_xpos[self.under_geoms]
                gap = p[:, 2] - UNDERSIDE_R - height_at(self.terrain, p[:, :2], xp=jnp)
                scrape = gap.min() < 0.001
        lifted = c[2] - self.caster_r - ground > LIFT
        return dict(tipped=tipped, scrape=scrape, lifted=lifted)

    def step(self, s, v, w):
        target = jnp.clip(cmd_to_wheels(v, w), -WHEEL_MAX, WHEEL_MAX)
        prm = s["prm"]
        if self.motor == "servo" and not self.dr:
            d = s["d"].replace(ctrl=target)
            d = jax.lax.fori_loop(0, self.n_sub, lambda _, dd: mjx.step(self.model, dd), d)
            return dict(s, d=d, last=target)
        model = self._model(prm)
        n_delay = jnp.round(prm["delay"] / self.h)

        def sub(k, c):
            d, integ = c
            tgt = jnp.where(k < n_delay, s["last"], target)
            if self.motor == "servo":
                return mjx.step(model, d.replace(ctrl=tgt)), integ
            wv = d.qvel[self.wheel_dof]
            err = tgt - wv
            integ = jnp.clip(integ + err * self.h, -prm["tau_stall"] / prm["ki"], prm["tau_stall"] / prm["ki"])
            tau = prm["kp"] * err + prm["ki"] * integ
            lim = prm["tau_stall"] * jnp.clip(1 - jnp.sign(tau) * wv / prm["w_noload"], 0.0, 1.0)
            return mjx.step(model, d.replace(ctrl=jnp.clip(tau, -lim, lim))), integ

        d, integ = jax.lax.fori_loop(0, self.n_sub, sub, (s["d"], s["integ"]))
        return dict(s, d=d, integ=integ, last=target)


class Unicycle:
    name = "kinematic"

    def __init__(self, dt_ctrl=DT_CTRL, wheel_max=WHEEL_MAX):
        self.dt = dt_ctrl
        self.wheel_max = wheel_max
        if wheel_max != WHEEL_MAX:
            self.name = f"kinematic_wheelmax{wheel_max:g}"

    def init(self, pose=jnp.zeros(3), key=None):
        return jnp.asarray(pose, jnp.float32)

    def pose(self, s):
        return s

    def sensors(self, s, key=None):
        return dict(grav_b=jnp.array([0.0, 0.0, -1.0]), vel=jnp.zeros(2))

    def step(self, s, v, w):
        wl, wr = jnp.clip(cmd_to_wheels(v, w), -self.wheel_max, self.wheel_max)
        v, w = wheels_to_cmd(wl, wr)
        th_mid = s[2] + 0.5 * w * self.dt
        return s + self.dt * jnp.stack([v * jnp.cos(th_mid), v * jnp.sin(th_mid), w])


class DelayedUnicycle:
    """Ideal unicycle plus the two things the MuJoCo model does not have but a
    ROS loop does: a command delay of `delay` whole control steps (stale odometry
    + cmd_vel transport) and a first-order wheel-speed lag with time constant
    `lag` s. Used to check how each controller copes with latency."""

    def __init__(self, delay=0, lag=0.0, dt_ctrl=DT_CTRL, wheel_max=WHEEL_MAX, n_sub=10):
        self.delay, self.lag, self.dt, self.wheel_max, self.n_sub = delay, lag, dt_ctrl, wheel_max, n_sub
        self.name = f"kin_delay{delay}_lag{lag * 1000:g}ms"

    def init(self, pose=jnp.zeros(3)):
        return dict(pose=jnp.asarray(pose, jnp.float32), queue=jnp.zeros((max(self.delay, 1), 2)),
                    wheels=jnp.zeros(2))

    def pose(self, s):
        return s["pose"]

    def sensors(self, s, key=None):
        """Flat ground; vel = (v, w) of the lagging wheels, like /odom's twist on the robot."""
        return dict(grav_b=jnp.array([0.0, 0.0, -1.0]), vel=jnp.stack(wheels_to_cmd(s["wheels"][0], s["wheels"][1])))

    def step(self, s, v, w):
        cmd = jnp.stack([v, w])
        if self.delay:
            use, queue = s["queue"][0], jnp.concatenate([s["queue"][1:], cmd[None]])
        else:
            use, queue = cmd, s["queue"]
        target = jnp.clip(cmd_to_wheels(use[0], use[1]), -self.wheel_max, self.wheel_max)
        h = self.dt / self.n_sub
        a = 1.0 if self.lag <= 0 else min(1.0, h / self.lag)

        def sub(_, c):
            pose, wh = c
            wh = wh + a * (target - wh)
            vv, ww = wheels_to_cmd(wh[0], wh[1])
            th_mid = pose[2] + 0.5 * ww * h
            return pose + h * jnp.stack([vv * jnp.cos(th_mid), vv * jnp.sin(th_mid), ww]), wh

        pose, wheels = jax.lax.fori_loop(0, self.n_sub, sub, (s["pose"], s["wheels"]))
        return dict(pose=pose, queue=queue, wheels=wheels)


def make_rollout(sim, controller):
    """Returns jitted f(refs [N,T,6], params [N,P], init_poses [N,3])
    -> (poses [N,T,3], cmds [N,T,2]).  controller(pose, ref_row, params) -> (v, w)."""

    def run_one(ref, p, init_pose):
        def body(state, r):
            pose = sim.pose(state)
            v, w = controller(pose, r, p)
            return sim.step(state, v, w), (pose, jnp.stack([v, w]))

        _, (poses, cmds) = jax.lax.scan(body, sim.init(init_pose), ref)
        return poses, cmds

    return jax.jit(jax.vmap(run_one))


def make_sensor_rollout(sim, controller, cstate0, n_rows=1, imu=True, noise_seed=0):
    """Rollout for controllers that use the robot's sensors and keep a state.

    controller(pose, rows [n_rows, 6], grav (3,), vel (2,), params, cstate) -> (v, w, cstate)
        rows = reference now, 1 step ahead, ..., n_rows - 1 steps ahead
        grav = IMU gravity direction in the robot frame (zeros if imu=False)
        vel  = measured (v, w) from the wheels (like /odom's twist)
    The controller never gets the terrain: only these sensors.

    Returns f(refs [N,T,C] padded (C = 6, or 12 with sensor_refs), params [N,P], init_poses [N,3], dr_keys [N,2] optional)
        -> dict(poses [N,T,3], cmds [N,T,2], grav [N,T,3] (true IMU reading, for scoring
        by terrain type), tipped [N], scrape [N], lifted [N] (caster came off the ground)). IMU noise uses a fixed seed; with a
        domain-randomized sim, dr_keys pick each robot's physical parameters (same key =
        same robot, so different controllers can be compared on the same robots)."""

    def run_one(ref, p, init_pose, key, dr_key):
        T = ref.shape[0]

        def body(c, t):
            s, cs, tipped, scrape, lifted = c
            pose = sim.pose(s)
            se = sim.sensors(s, jax.random.fold_in(key, t))
            g = se["grav_b"] if imu else jnp.zeros(3)
            rows = ref[jnp.minimum(t + jnp.arange(n_rows), T - 1)]
            v, w, cs = controller(pose, rows, g, se["vel"], p, cs)
            s = sim.step(s, v, w)
            if hasattr(sim, "events"):
                ev = sim.events(s)
                tipped, scrape, lifted = tipped | ev["tipped"], scrape | ev["scrape"], lifted | ev["lifted"]
            return (s, cs, tipped, scrape, lifted), (pose, jnp.stack([v, w]), sim.sensors(s)["grav_b"])

        f0 = jnp.bool_(False)
        c0 = (sim.init(init_pose, dr_key), jnp.asarray(cstate0, jnp.float32), f0, f0, f0)
        (_, _, tipped, scrape, lifted), (poses, cmds, grav) = jax.lax.scan(body, c0, jnp.arange(T))
        return dict(poses=poses, cmds=cmds, grav=grav, tipped=tipped, scrape=scrape, lifted=lifted)

    f = jax.jit(jax.vmap(run_one))

    def rollout(refs, params, init_poses, dr_keys=None):
        keys = jax.random.split(jax.random.PRNGKey(noise_seed), refs.shape[0])
        if dr_keys is None:
            dr_keys = keys
        return f(jnp.asarray(refs, jnp.float32), jnp.asarray(params, jnp.float32),
                 jnp.asarray(init_poses, jnp.float32), keys, jnp.asarray(dr_keys))

    return rollout


def make_window_rollout(sim, controller, n_ahead):
    """Like make_rollout, but the controller sees the reference rows t .. t + n_ahead
    (held at the last row): controller(pose, rows [n_ahead + 1, 6], params)."""

    def run_one(ref, p, init_pose):
        T = ref.shape[0]

        def body(state, t):
            pose = sim.pose(state)
            v, w = controller(pose, ref[jnp.minimum(t + jnp.arange(n_ahead + 1), T - 1)], p)
            return sim.step(state, v, w), (pose, jnp.stack([v, w]))

        _, (poses, cmds) = jax.lax.scan(body, sim.init(init_pose), jnp.arange(T))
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
