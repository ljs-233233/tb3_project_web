"""Which plant difference causes which part of the sim-to-real gap? One-at-a-time ablation of the
log-identified model (07_identified_model.py) on the 4 slow paths (no wheel needs > 0.17 m/s).

Variants (kinematic unicycle, 20 Hz, same controllers / start / metrics as 02):
    identified     delay 3 steps (0.15 s), lag 0.05 s, wheel gain 0.94, wheel cap 0.19 m/s
    no_gain_loss   gain 1.0                      (wheels reach the commanded speed)
    delay_1        delay 1 step (0.05 s)         (the repo's real-like delay)
    no_delay       delay 0
    no_cap         cap 6.9 rad/s x 0.033 m = 0.2277 m/s (MuJoCo's ctrlrange)
    near_mujoco    delay 0, lag 0.025 s, gain 1, cap 0.2277 m/s (kinematic stand-in for MuJoCo)
Out: .cache/out/ablation.csv (per variant, controller, path) and .cache/out/ablation_summary.csv
     (mean over the 4 slow paths of RMS cm, along-track mean cm, turn jitter, % wheel cmd >= 0.19)
Run time: about 1 minute.
"""
import sys

sys.dont_write_bytecode = True

import importlib

import numpy as np
import pandas as pd

import common as C

sys.path.insert(0, str(C.SIM))
from tb3sim.sim import WHEEL_MAX, WHEEL_R  # noqa: E402

R = importlib.import_module("02_sim_rollouts")
I = importlib.import_module("07_identified_model")
D4 = importlib.import_module("04_pp_vs_lab8")

cap = C.REAL_WHEEL / WHEEL_R
G = I.GainDelayedUnicycle
VARIANTS = {"identified": G(gain=0.94, delay=3, lag=0.05, wheel_max=cap),
            "no_gain_loss": G(gain=1.0, delay=3, lag=0.05, wheel_max=cap),
            "delay_1": G(gain=0.94, delay=1, lag=0.05, wheel_max=cap),
            "no_delay": G(gain=0.94, delay=0, lag=0.05, wheel_max=cap),
            "no_cap": G(gain=0.94, delay=3, lag=0.05, wheel_max=WHEEL_MAX),
            "near_mujoco": G(gain=1.0, delay=0, lag=0.025, wheel_max=WHEEL_MAX)}
R.sims = lambda: VARIANTS
R.CTRLS = ["lab8", "lab8_tuned", "pp", "pp_tuned", "rl_lab8_dec9", "rl_lab8_op", "rl_lab8_smo", "rl_pp_dec9",
           "rl_pp_op", "rl_pp_smo"]
SLOW = ["sine_slow", "spiral_slow", "star_slow", "star_round_slow"]
rows, store = R.main()
A = pd.DataFrame(rows)
A = A[A.path.isin(SLOW)].copy()
# along-track mean error (timing lag) per run, from the stored poses
lag = {}
for key in store:
    if key.endswith("|pose"):
        continue
    sname, ck, path = key.split("|")
    if path not in SLOW:
        continue
    ref, _ = C.load_traj(path)
    n = len(ref)
    pose = store[key + "|pose"][:n].astype(float)
    t = np.arange(n) * C.DT
    px, py = pose[:, 0] + C.L * np.cos(pose[:, 2]), pose[:, 1] + C.L * np.sin(pose[:, 2])
    along = np.cos(ref[:, 4]) * (px - ref[:, 0]) + np.sin(ref[:, 4]) * (py - ref[:, 1])
    lag[(sname, ck, path)] = float(np.mean(along) * 100)
A["along_mean_cm"] = [lag[(r.sim, r.ckey, r.path)] for r in A.itertuples()]
A.to_csv(C.OUT / "ablation.csv", index=False, float_format="%.8g")
Sm = A.groupby(["ckey", "sim"]).agg(rms_cm=("rms_cm", "mean"), along_mean_cm=("along_mean_cm", "mean"),
                                    jit_mean=("jit_mean", "median"), wheel019=("wheel019", "mean"),
                                    v_lim=("v_lim", "mean")).reset_index()
Sm.to_csv(C.OUT / "ablation_summary.csv", index=False, float_format="%.8g")
pd.set_option("display.width", 250)
for m in ("rms_cm", "along_mean_cm", "jit_mean", "wheel019"):
    t = Sm.pivot(index="ckey", columns="sim", values=m)[list(VARIANTS)]
    t = t.reindex([k for k in C.ORDER if k in t.index])
    print("====", m)
    print(t.round(3).to_string())
