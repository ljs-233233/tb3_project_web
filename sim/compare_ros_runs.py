"""Compare ROS runs (Gazebo or real robot) with MJX and the kinematic model
on the same trajectory, controller and gains (lab8, lab8_shift, pp, lab8_tuned, pp_tuned,
rl, rl_lab8, rl_pp, ...).

Run:  cd ~/tb3_project/sim && python compare_ros_runs.py ../runs/gazebo
"""
import json
import sys
from functools import partial
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from tb3sim.controllers import lab8_point_offset
from tb3sim.runners import BASE_OF, Batch, load_layers
from tb3sim.runners import run as run_controller
from tb3sim.sim import DT_CTRL, MjxBurger, Unicycle, make_rollout, metrics

run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "../runs/gazebo").resolve()
traj_dir = Path(__file__).resolve().parent.parent / "trajectories"
SETTLE = 3.0
sims = {"mjx": MjxBurger(), "kinematic": Unicycle(), "kin_nolimit": Unicycle(wheel_max=1e3)}
rollouts = {}

print(f"{'run':<32} {'scored':<7} {'ROS':>8} {'MJX':>8} {'kinem.':>8} {'kin,no wheel cap':>17}   (RMS error, cm)")
for js in sorted(run_dir.glob("*.json")):
    s = json.loads(js.read_text())
    shift = s["controller"] == "lab8_shift"
    l = s["offset_l"]
    d = np.load(traj_dir / f"{Path(s['trajectory']).stem}.npz")
    ref = d["ref"].astype(np.float32)
    if s["controller"] in ("lab8_tuned", "pp_tuned"):  # tune_classical.py's controllers, the run's numbers
        import tune_classical as tc
        tc.SIMS.update({name: (lambda sim=sim: sim) for name, sim in sims.items()})
        params = ([s["k1"], s["k2"], s["preview"]] if s["controller"] == "lab8_tuned"
                  else [s["pp_tau"], s["pp_kv"], s["pp_ld_min"]])
        data = tc.batch_of([ref])
        out = {name: float(tc.run(name, s["controller"], data, params)[0][0]) * 100 for name in sims}
        print(f"{js.stem:<32} {'point':<7} {s['offset_point_rms_err_cm']:8.2f} {out['mjx']:8.2f} "
              f"{out['kinematic']:8.2f} {out['kin_nolimit']:17.2f}")
        continue
    if s["controller"] in ("pp", *BASE_OF):        # same point as lab8, run through tb3sim.runners
        batch = Batch([ref])
        layers = params = None
        if s["controller"] in BASE_OF:              # same policy file, from this repo's policies/
            layers = load_layers(traj_dir.parent / "policies" / Path(s["policy"]).name)
        else:
            params = [(s["pp_tau"], s["pp_kv"])]
        out = {name: float(run_controller(sim, s["controller"], batch, params, layers)[0]["rms_err"][0, 0]) * 100
               for name, sim in sims.items()}
        print(f"{js.stem:<32} {'point':<7} {s['offset_point_rms_err_cm']:8.2f} {out['mjx']:8.2f} "
              f"{out['kinematic']:8.2f} {out['kin_nolimit']:17.2f}")
        continue
    L = len(ref)
    T = L + int(SETTLE / DT_CTRL)
    refs = np.zeros((1, T, 6), np.float32)
    refs[0, :L] = ref
    refs[0, L:, :2] = ref[-1, :2]
    refs[0, L:, 4] = ref[-1, 4]
    init = jnp.array([[0.0 if shift else -l, 0.0, 0.0]], jnp.float32)
    scored = "center" if shift else "point"
    off = jnp.array([0.0 if shift else l], jnp.float32)
    params = jnp.array([[s["k1"], s["k2"], l]], jnp.float32)
    out = {}
    for name, sim in sims.items():
        key = (name, s["controller"], s["w_max"], T)
        if key not in rollouts:
            rollouts[key] = make_rollout(sim, partial(lab8_point_offset, shift_ref=shift, w_max=s["w_max"]))
        poses, cmds = rollouts[key](jnp.asarray(refs), params, init)
        m = metrics(jnp.asarray(refs), jnp.array([L]), poses, cmds, eval_offset=off, w_max=s["w_max"])
        out[name] = float(m["rms_err"][0]) * 100
    ros = s["center_rms_err_cm"] if shift else s["offset_point_rms_err_cm"]
    print(f"{js.stem:<32} {scored:<7} {ros:8.2f} {out['mjx']:8.2f} {out['kinematic']:8.2f} {out['kin_nolimit']:17.2f}")
