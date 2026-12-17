"""A plant model with the numbers measured from our own real-robot logs (03_plant_id.py), and
what it predicts for every controller, next to the repo's 'real-like' model.

    identified   kinematic unicycle; command delay 3 control steps (0.15 s), first-order wheel lag
                 0.05 s, achieved wheel speed = 0.94 x command (03: turn gain 0.93, speed gain 0.95
                 median on low-saturation runs), capped at 0.19 m/s (sim/tune_classical.py:64)
    identified_b same but delay 2 steps (0.10 s) + lag 0.10 s (the split found on chattering runs)
    reallike     the repo's model: delay 1 step (0.05 s), lag 0.18 s, gain 1, cap 0.19 m/s
Same controllers, paths, start and metrics as 02_sim_rollouts.py.
Out: .cache/out/sim_metrics_identified.csv, .cache/out/sim_cmds_identified.npz
Run time: about 20 seconds.
"""
import sys

sys.dont_write_bytecode = True

import time

import numpy as np

import common as C

sys.path.insert(0, str(C.SIM))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from tb3sim.sim import WHEEL_R, DelayedUnicycle, cmd_to_wheels, wheels_to_cmd  # noqa: E402

import importlib  # noqa: E402
R = importlib.import_module("02_sim_rollouts")


class GainDelayedUnicycle(DelayedUnicycle):
    """DelayedUnicycle whose wheels reach only `gain` x the commanded speed (then the cap)."""

    def __init__(self, gain=1.0, **kw):
        super().__init__(**kw)
        self.gain = gain
        self.name = f"kin_delay{self.delay}_lag{self.lag * 1000:g}ms_gain{gain:g}"

    def step(self, s, v, w):
        cmd = jnp.stack([v, w])
        if self.delay:
            use, queue = s["queue"][0], jnp.concatenate([s["queue"][1:], cmd[None]])
        else:
            use, queue = cmd, s["queue"]
        target = jnp.clip(self.gain * cmd_to_wheels(use[0], use[1]), -self.wheel_max, self.wheel_max)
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


def main():
    import pandas as pd
    cap = C.REAL_WHEEL / WHEEL_R
    sims = {"identified": GainDelayedUnicycle(gain=0.94, delay=3, lag=0.05, wheel_max=cap),
            "identified_b": GainDelayedUnicycle(gain=0.94, delay=2, lag=0.10, wheel_max=cap)}
    R.sims = lambda: sims                      # reuse 02's rollout loop with these simulators
    rows, store = R.main()
    pd.DataFrame(rows).to_csv(C.OUT / "sim_metrics_identified.csv", index=False, float_format="%.8g")
    np.savez_compressed(C.OUT / "sim_cmds_identified.npz", **store)
    print("wrote", C.OUT / "sim_metrics_identified.csv")


if __name__ == "__main__":
    main()
