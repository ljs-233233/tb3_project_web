"""Open-loop sanity checks of the Burger model + speed test.

Run:  cd ~/tb3_project/sim && python sanity_check.py
"""
import time

import jax
import jax.numpy as jnp
import numpy as np

from tb3sim.sim import MjxBurger, Unicycle, DT_CTRL


def open_loop(sim, v, w, seconds):
    s = sim.init()
    step = jax.jit(sim.step)
    for _ in range(int(round(seconds / DT_CTRL))):
        s = step(s, v, w)
    return np.asarray(sim.pose(s))


for sim in (Unicycle(), MjxBurger()):
    fwd = open_loop(sim, 0.2, 0.0, 5.0)
    spin = open_loop(sim, 0.0, 1.0, np.pi / 2)
    print(f"[{sim.name}] drive 0.2 m/s for 5 s -> x={fwd[0]:.3f} y={fwd[1]:.3f} (expect ~1.0, 0)")
    print(f"[{sim.name}] spin 1 rad/s for pi/2 s -> yaw={spin[2]:.3f} (expect ~1.571)")

# speed: N parallel robots, 20 s of driving each
sim = MjxBurger()
N, steps = 4096, int(20 / DT_CTRL)


@jax.jit
def run(v):
    def one(vi):
        def body(s, _):
            return sim.step(s, vi, 0.5), None
        s, _ = jax.lax.scan(body, sim.init(), None, length=steps)
        return sim.pose(s)
    return jax.vmap(one)(v)


v = jnp.linspace(0.05, 0.2, N)
t0 = time.time(); jax.block_until_ready(run(v)); t1 = time.time()
jax.block_until_ready(run(v)); t2 = time.time()
phys = N * steps * sim.n_sub
print(f"MJX: compile+run {t1 - t0:.1f}s, run {t2 - t1:.2f}s, {phys / (t2 - t1):,.0f} physics steps/s, "
      f"{N * steps * DT_CTRL / (t2 - t1):,.0f}x real time total")
