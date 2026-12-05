"""RL tracking policies: what they see (observe), how actions become commands
(command) and the network (mlp).

The same code runs in training (xp = jax.numpy, on the GPU) and in the ROS
node (xp = numpy), so the robot computes exactly what the policy was trained on.

Three kinds of policy, set by BASE (stored in the policy file):
    none   pure RL: the network outputs (v, w) directly, no controller inside
           (policies/rl_pure.npz)
    lab8   residual RL on Lab 8 (RLPP-style): v, w = Lab 8 (k = 1, l = 0.10)
           + a bounded correction, |dv| <= DV, |dw| <= DW (policies/rl_lab8.npz)
    pp     residual RL on pure pursuit (as in RLPP): pure pursuit (TAU, KV of
           pure_pursuit.py) + the same bounded correction (policies/rl_pp.npz)
All are trained to keep the same point Lab 8 tracks (L_POINT = 0.10 m in front
of the robot center) on the reference, and their commands are clipped to the
same limits as Lab 8 (|v| <= 0.22 m/s, |w| <= 2.0 rad/s), so they are scored
on equal terms. A residual policy can never be more than (DV, DW) away from its
base controller, so its worst case stays close to the base.

Observation (all relative to the robot, so it works anywhere on the floor):
    err      tracking error of the point now, robot frame, x20 (cm-level detail)
    ahead    reference points 0..1 s ahead, relative to the point, robot frame, x5
    vel      reference velocity now in the robot frame / V_MAX, turn rate / W_MAX
    prev     its previous command (v / V_MAX, w / W_MAX)
    base     residual policies only: the base controller's command now (v / V_MAX, w / W_MAX)
Observation version 2 (terrain policies) appends:
    grav     IMU gravity direction in the robot frame, forward and left parts, x5
             (0 on flat floor; nose up -> forward part < 0). Zeros = "no IMU".
    odom     measured (v, w) from the wheel encoders (/odom twist), / V_MAX, / W_MAX
The policy never sees the terrain itself: slopes reach it only through the IMU.
Order: err, ahead, vel, prev, [base], [grav, odom], so version-1 files load unchanged.
Action: 2 numbers in [-1, 1]; command() turns them into (v, w).
"""
import numpy as np

from tb3_tracking import pure_pursuit

L_POINT = 0.10
V_MAX = 0.22
W_MAX = 2.0
DT = 0.05
LOOKAHEAD = (0, 2, 4, 6, 8, 12, 16, 20)          # control steps ahead (x 0.05 s)
OBS_DIM = 2 + 2 * len(LOOKAHEAD) + 3 + 2          # pure RL, version 1; residual adds 2, version 2 adds 4

BASES = ("none", "lab8", "pp")
DV = 0.05            # m/s:   largest residual on v (23% of V_MAX)
DW = 0.5             # rad/s: largest residual on w (25% of W_MAX)
LAB8_K = 1.0         # base gains (class defaults); stored in the file and checked on load
PP_TAU = pure_pursuit.TAU
PP_KV = pure_pursuit.KV


def obs_dim(base="none", version=1):
    return OBS_DIM + (0 if base == "none" else 2) + (0 if version == 1 else 4)


def observe(pose, rows, prev, xp=np, base_cmd=None, grav=None, vel=None):
    """pose (x, y, theta) of the robot center; rows [len(LOOKAHEAD), 6] reference
    rows (x_d, y_d, xdot_d, ydot_d, theta_d, thetadot_d) at t + k*DT; prev (2,);
    base_cmd (v, w) of the base controller, residual policies only.
    Version 2: also grav (IMU gravity direction, robot frame, (3,)) and vel
    (measured v, w); give both or neither."""
    c, s = xp.cos(pose[2]), xp.sin(pose[2])
    px, py = pose[0] + L_POINT * c, pose[1] + L_POINT * s
    dx, dy = rows[:, 0] - px, rows[:, 1] - py
    fwd, left = c * dx + s * dy, -s * dx + c * dy
    err = xp.clip(xp.stack([fwd[0], left[0]]) * 20.0, -5.0, 5.0)
    ahead = xp.clip(xp.concatenate([fwd, left]) * 5.0, -5.0, 5.0)
    r0 = rows[0]
    vel_ref = xp.stack([(c * r0[2] + s * r0[3]) / V_MAX, (-s * r0[2] + c * r0[3]) / V_MAX, r0[5] / W_MAX])
    parts = [err, ahead, vel_ref, prev]
    if base_cmd is not None:
        parts.append(xp.stack([base_cmd[0] / V_MAX, base_cmd[1] / W_MAX]))
    if grav is not None:
        parts += [xp.clip(5.0 * grav[:2], -5.0, 5.0), xp.stack([vel[0] / V_MAX, vel[1] / W_MAX])]
    return xp.concatenate(parts)


def command(a, base_cmd=None, xp=np):
    """Network output -> (v, w). Pure RL: v = V_MAX a0, w = W_MAX a1.
    Residual: base command + (DV a0, DW a1), clipped to the robot limits."""
    a = xp.clip(a, -1.0, 1.0)
    if base_cmd is None:
        return V_MAX * a[0], W_MAX * a[1]
    return (xp.clip(base_cmd[0] + DV * a[0], -V_MAX, V_MAX),
            xp.clip(base_cmd[1] + DW * a[1], -W_MAX, W_MAX))


def mlp(layers, x, xp=np):
    """layers = [(W, b), ...]; tanh hidden layers, linear output."""
    for W, b in layers[:-1]:
        x = xp.tanh(x @ W + b)
    W, b = layers[-1]
    return x @ W + b


def save(path, layers, base="none", obs_version=1, **meta):
    assert base in BASES
    arrays = {f"W{i}": np.asarray(W, np.float32) for i, (W, _) in enumerate(layers)}
    arrays.update({f"b{i}": np.asarray(b, np.float32) for i, (_, b) in enumerate(layers)})
    np.savez(path, n_layers=len(layers), l_point=L_POINT, v_max=V_MAX, w_max=W_MAX,
             lookahead=np.array(LOOKAHEAD), base=base, dv=DV, dw=DW, lab8_k=LAB8_K,
             pp_tau=PP_TAU, pp_kv=PP_KV, obs_version=obs_version, **arrays, **meta)


def base_of(path):
    """'none', 'lab8' or 'pp' (files from before residual policies are pure RL)."""
    d = np.load(path)
    return str(d["base"]) if "base" in d else "none"


def obs_version(path):
    """1 (no IMU inputs) or 2 (terrain: IMU gravity + odometry twist)."""
    d = np.load(path)
    return int(d["obs_version"]) if "obs_version" in d else 1


def load(path):
    d = np.load(path)
    assert float(d["l_point"]) == L_POINT and tuple(d["lookahead"]) == LOOKAHEAD, \
        "policy was trained with a different observation; retrain or use the matching rl_policy.py"
    base = base_of(path)
    if base != "none":
        trained = (float(d["dv"]), float(d["dw"]), float(d["lab8_k"]), float(d["pp_tau"]), float(d["pp_kv"]))
        assert trained == (DV, DW, LAB8_K, PP_TAU, PP_KV), \
            f"policy was trained with residual bounds / base gains {trained}; retrain or match rl_policy.py"
    layers = [(d[f"W{i}"].astype(np.float64), d[f"b{i}"].astype(np.float64)) for i in range(int(d["n_layers"]))]
    assert layers[0][0].shape[0] == obs_dim(base, obs_version(path)), "policy file does not match its observation size"
    return layers


class Policy:
    """NumPy policy for the ROS node / viewer. Call reset() before each run.
    Residual policies need the base controller's command: policy(pose, rows, base_cmd)."""

    def __init__(self, path):
        self.base = base_of(path)
        self.layers = load(path)
        self.version = obs_version(path)
        self.reset()

    def reset(self):
        self.prev = np.zeros(2)

    def __call__(self, pose, rows, base_cmd=None, grav=None, vel=None):
        """base_cmd: the base controller's (v, w), exactly when it is a residual policy.
        grav (IMU gravity direction, robot frame) and vel (odom v, w) are used by
        version-2 policies; missing ones count as flat / standing still."""
        if (self.base == "none") != (base_cmd is None):
            raise ValueError(f"policy base is '{self.base}': pass base_cmd exactly when it is a residual policy")
        bc = None if base_cmd is None else np.asarray(base_cmd, float)
        extra = {}
        if self.version >= 2:
            extra = dict(grav=np.asarray(grav if grav is not None else (0.0, 0.0, -1.0), float),
                         vel=np.asarray(vel if vel is not None else (0.0, 0.0), float))
        obs = observe(np.asarray(pose, float), np.asarray(rows, float), self.prev, base_cmd=bc, **extra)
        v, w = command(mlp(self.layers, obs), bc)
        self.prev = np.array([v / V_MAX, w / W_MAX])
        return float(v), float(w)
