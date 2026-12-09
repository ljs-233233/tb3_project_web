"""Run any of the tracking controllers on a batch of reference trajectories,
all scored the same way (the point 0.10 m ahead of the robot vs the reference).

    lab8     Lab 8 point-offset controller (class code), params (k1, k2, l)
    pp       pure pursuit on the center reference, params (tau, kv)
    rl       pure RL                         policies/rl_pure.npz
    rl_lab8  Lab 8 + bounded RL residual     policies/rl_lab8.npz
    rl_pp    pure pursuit + bounded residual policies/rl_pp.npz
    rl_lab8_op, rl_pp_smo, ...           policies/rl_lab8_op.npz, ... (see rl_policy.py)

Every run starts with the tracked point on the start of the path, heading +x.
"""
from functools import partial

import jax.numpy as jnp
import numpy as np

from .controllers import lab8_point_offset, pure_pursuit
from .rl import SETTLE, P, center_refs, make_policy_rollout, pad
from .sim import DT_CTRL, make_rollout, make_window_rollout, metrics
from .trajectories import ROOT

RL_CONTROLLERS = P.rl_controllers(ROOT / "policies")     # rl, rl_lab8, rl_lab8_op, ..., rl_pp, rl_pp_smo, ...
CONTROLLERS = ("lab8", "pp") + RL_CONTROLLERS
BASE_OF = {c: P.controller_base(c) for c in RL_CONTROLLERS}
POLICY_FILE = {c: P.policy_file(c) for c in RL_CONTROLLERS}
LABEL = {"lab8": "Lab 8", "pp": "pure pursuit", "rl": "pure RL", "rl_lab8": "RL residual on Lab 8",
         "rl_pp": "RL residual on pure pursuit"}
for _c in RL_CONTROLLERS:                                   # "RL residual on Lab 8 (flat)"
    if _c not in LABEL:
        _stem = "rl" if BASE_OF[_c] == "none" else f"rl_{BASE_OF[_c]}"
        LABEL[_c] = f"{LABEL[_stem]} ({P.controller_tag(_c).replace('_', ' ')})"
DEFAULT_PARAMS = {"lab8": (1.0, 1.0, P.L_POINT), "pp": (P.PP_TAU, P.PP_KV)}
LOOK = max(P.LOOKAHEAD)
_cache = {}


class Batch:
    """Point references, their center references and lengths, padded to one length
    (hold the last point for `settle` s)."""

    def __init__(self, trajs, settle=SETTLE):
        self.lens = np.array([len(t) for t in trajs])
        self.T = int(self.lens.max() + int(settle / DT_CTRL))
        self.refs = np.stack([pad(np.asarray(t, np.float32), self.T) for t in trajs])
        self.centers = center_refs(self.refs, self.lens)

    def __len__(self):
        return len(self.lens)


def policy_path(controller):
    return ROOT / "policies" / P.policy_file(controller)


def load_layers(path):
    return [tuple(map(jnp.asarray, wb)) for wb in P.load(path)]


def run(sim, controller, batch, params=None, layers=None, policy=None, bounds=None, obs_version=None, imu=True):
    """Runs every trajectory of `batch` with each row of params ([K, n_params], default:
    the controller's defaults, K = 1). RL controllers take layers (default: the policy
    file, or `policy`, another .npz of the same kind), bounds (dv, dw) of the residual
    and obs_version (default: as stored in that file; imu=False hides the IMU of a
    terrain policy). Returns metrics {name: [K, N]} (numpy, SI units), poses [K, N, T, 3]."""
    N, T = len(batch), batch.T
    rl = P.policy_file(controller) is not None
    if rl:
        K = 1
        path = policy or policy_path(controller)
        if layers is None:
            layers = load_layers(path)
            bounds = bounds or P.bounds(path)
            obs_version = obs_version or P.obs_version(path)
        bounds = tuple(bounds or (P.DV, P.DW))
        obs_version = obs_version or 1
    else:
        params = np.atleast_2d(np.asarray(DEFAULT_PARAMS[controller] if params is None else params, np.float32))
        K = len(params)
    refs = jnp.asarray(np.tile(batch.refs, (K, 1, 1)))
    cens = jnp.asarray(np.tile(batch.centers, (K, 1, 1)))
    lens = jnp.asarray(np.tile(batch.lens, K))
    init = jnp.tile(jnp.array([[-P.L_POINT, 0.0, 0.0]], jnp.float32), (K * N, 1))
    key = (id(sim), controller, T, (bounds, obs_version, imu) if rl else None)
    if key not in _cache:
        if controller == "lab8":
            _cache[key] = make_rollout(sim, partial(lab8_point_offset, shift_ref=False, w_max=P.W_MAX))
        elif controller == "pp":
            _cache[key] = make_window_rollout(sim, partial(pure_pursuit, w_max=P.W_MAX), LOOK)
        else:
            _cache[key] = make_policy_rollout(sim, T, P.controller_base(controller), bounds,
                                              obs_version=obs_version, imu=imu)
    f = _cache[key]
    if controller == "lab8":
        poses, cmds = f(refs, jnp.asarray(np.repeat(params, N, 0)), init)
    elif controller == "pp":
        poses, cmds = f(cens, jnp.asarray(np.repeat(params, N, 0)), init)
    else:
        poses, cmds = f(layers, refs, cens, init)
    m = metrics(refs, lens, poses, cmds, eval_offset=jnp.full(K * N, P.L_POINT), w_max=P.W_MAX)
    return ({k: np.asarray(v).reshape(K, N) for k, v in m.items()},
            np.asarray(poses).reshape(K, N, T, 3))
