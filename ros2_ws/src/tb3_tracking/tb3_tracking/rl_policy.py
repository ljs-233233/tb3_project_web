"""Pure-RL tracking policy: what it sees (observe) and the network (mlp).

The same code runs in training (xp = jax.numpy, on the GPU) and in the ROS
node (xp = numpy), so the robot computes exactly what the policy was trained on.

No Lab 8 controller inside: a neural network maps the observation straight to
(v, w). It is trained to keep the same point Lab 8 tracks (L_POINT = 0.10 m in
front of the robot center) on the reference, and its commands are clipped to
the same limits as Lab 8 (|v| <= 0.22 m/s, |w| <= 2.0 rad/s), so the two are
scored on equal terms.

Observation (all relative to the robot, so it works anywhere on the floor):
    err      tracking error of the point now, robot frame, x20 (cm-level detail)
    ahead    reference points 0..1 s ahead, relative to the point, robot frame, x5
    vel      reference velocity now in the robot frame / V_MAX, turn rate / W_MAX
    prev     its previous command, normalized to [-1, 1]
Action: 2 numbers in [-1, 1] -> v = V_MAX * a0, w = W_MAX * a1.
"""
import numpy as np

L_POINT = 0.10
V_MAX = 0.22
W_MAX = 2.0
DT = 0.05
LOOKAHEAD = (0, 2, 4, 6, 8, 12, 16, 20)          # control steps ahead (x 0.05 s)
OBS_DIM = 2 + 2 * len(LOOKAHEAD) + 3 + 2


def observe(pose, rows, prev, xp=np):
    """pose (x, y, theta) of the robot center; rows [len(LOOKAHEAD), 6] reference
    rows (x_d, y_d, xdot_d, ydot_d, theta_d, thetadot_d) at t + k*DT; prev (2,)."""
    c, s = xp.cos(pose[2]), xp.sin(pose[2])
    px, py = pose[0] + L_POINT * c, pose[1] + L_POINT * s
    dx, dy = rows[:, 0] - px, rows[:, 1] - py
    fwd, left = c * dx + s * dy, -s * dx + c * dy
    err = xp.clip(xp.stack([fwd[0], left[0]]) * 20.0, -5.0, 5.0)
    ahead = xp.clip(xp.concatenate([fwd, left]) * 5.0, -5.0, 5.0)
    r0 = rows[0]
    vel = xp.stack([(c * r0[2] + s * r0[3]) / V_MAX, (-s * r0[2] + c * r0[3]) / V_MAX, r0[5] / W_MAX])
    return xp.concatenate([err, ahead, vel, prev])


def mlp(layers, x, xp=np):
    """layers = [(W, b), ...]; tanh hidden layers, linear output."""
    for W, b in layers[:-1]:
        x = xp.tanh(x @ W + b)
    W, b = layers[-1]
    return x @ W + b


def save(path, layers, **meta):
    arrays = {f"W{i}": np.asarray(W, np.float32) for i, (W, _) in enumerate(layers)}
    arrays.update({f"b{i}": np.asarray(b, np.float32) for i, (_, b) in enumerate(layers)})
    np.savez(path, n_layers=len(layers), l_point=L_POINT, v_max=V_MAX, w_max=W_MAX,
             lookahead=np.array(LOOKAHEAD), **arrays, **meta)


def load(path):
    d = np.load(path)
    assert float(d["l_point"]) == L_POINT and tuple(d["lookahead"]) == LOOKAHEAD, \
        "policy was trained with a different observation; retrain or use the matching rl_policy.py"
    return [(d[f"W{i}"].astype(np.float64), d[f"b{i}"].astype(np.float64)) for i in range(int(d["n_layers"]))]


class Policy:
    """NumPy policy for the ROS node / viewer. Call reset() before each run."""

    def __init__(self, path):
        self.layers = load(path)
        self.reset()

    def reset(self):
        self.prev = np.zeros(2)

    def __call__(self, pose, rows):
        obs = observe(np.asarray(pose, float), np.asarray(rows, float), self.prev)
        a = np.clip(mlp(self.layers, obs), -1.0, 1.0)
        self.prev = a
        return V_MAX * a[0], W_MAX * a[1]
