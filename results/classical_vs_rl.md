# Tuned classical controllers vs RL (simulation)

Tuned = Optuna on the training bank and score of the _op policies (rl_*_op) (sim/tune_classical.py). Sims: MuJoCo (training model), delay 50 ms (1 step delay, 25 ms wheel lag; the second scoring sim), real-like (1 step delay, 0.18 s wheel lag, wheels capped at 0.19 m/s, as measured on the real robot; nobody was tuned or trained on it). RMS error of the tracked point in cm.

Tuned numbers: lab8: k_fwd = 8.57, k_side = 8.38, preview = 0.00114; pp: tau = 0.317, kv = 12.7, ld_min = 0.0205

## 50 held-out paths (tune_rl.py's tuning set, never trained or tuned on)

| controller | MuJoCo RMS cm | delay 50 ms RMS cm | real-like RMS cm | delay 50 ms jitter | real-like saturated % |
|---|---|---|---|---|---|
| lab8 | 0.260 | 0.491 | 1.868 | 0.017 | 5 |
| lab8_tuned | 0.061 | 0.134 | 1.235 | 0.019 | 25 |
| rl_lab8 | 0.015 | 0.050 | 1.204 | 0.024 | 18 |
| rl_lab8_op | 0.020 | 0.061 | 1.171 | 0.021 | 14 |
| rl_lab8_smo | 0.223 | 0.291 | 1.657 | 0.016 | 1 |
| pp | 1.480 | 1.528 | 4.515 | 0.023 | 29 |
| pp_tuned | 0.606 | 0.627 | 3.690 | 0.026 | 41 |
| rl_pp | 0.409 | 0.460 | 1.694 | 0.036 | 24 |
| rl_pp_op | 0.370 | 0.494 | 1.683 | 0.223 | 26 |
| rl_pp_smo | 0.569 | 0.594 | 1.787 | 0.018 | 12 |

## shared test paths, MuJoCo

| controller | eight | sine | spiral | star | star_round | mean |
|---|---|---|---|---|---|---|
| lab8 | 0.22 | 0.32 | 0.12 | 0.73 | 0.51 | 0.38 |
| lab8_tuned | 0.05 | 0.06 | 0.03 | 0.36 | 0.35 | 0.17 |
| rl_lab8 | 0.01 | 0.01 | 0.01 | 0.29 | 0.27 | 0.12 |
| rl_lab8_op | 0.01 | 0.01 | 0.01 | 0.26 | 0.26 | 0.11 |
| rl_lab8_smo | 0.24 | 0.24 | 0.20 | 0.68 | 0.54 | 0.38 |
| pp | 0.15 | 0.61 | 0.19 | 5.33 | 1.18 | 1.49 |
| pp_tuned | 0.04 | 0.06 | 0.06 | 2.56 | 0.55 | 0.65 |
| rl_pp | 0.01 | 0.03 | 0.02 | 2.45 | 0.36 | 0.58 |
| rl_pp_op | 0.03 | 0.04 | 0.02 | 2.74 | 0.29 | 0.62 |
| rl_pp_smo | 0.28 | 0.31 | 0.33 | 3.24 | 0.58 | 0.95 |

## shared test paths, real-like

| controller | eight | sine | spiral | star | star_round | mean |
|---|---|---|---|---|---|---|
| lab8 | 2.69 | 2.62 | 3.91 | 8.47 | 6.01 | 4.74 |
| lab8_tuned | 2.47 | 2.31 | 2.13 | 15.76 | 5.31 | 5.60 |
| rl_lab8 | 2.42 | 2.18 | 2.68 | 8.37 | 4.98 | 4.13 |
| rl_lab8_op | 2.28 | 2.21 | 2.41 | 8.00 | 5.03 | 3.99 |
| rl_lab8_smo | 2.72 | 2.74 | 4.07 | 8.56 | 5.93 | 4.80 |
| pp | 2.96 | 6.47 | 3.39 | 17.76 | 8.21 | 7.76 |
| pp_tuned | 2.74 | 6.15 | 3.41 | 15.38 | 7.91 | 7.12 |
| rl_pp | 2.13 | 2.19 | 2.36 | 10.42 | 5.32 | 4.48 |
| rl_pp_op | 2.18 | 2.32 | 2.35 | 12.15 | 5.22 | 4.85 |
| rl_pp_smo | 2.64 | 2.28 | 2.45 | 16.06 | 6.10 | 5.91 |

## slow paths (fit the real wheel speed), MuJoCo

| controller | sine_slow | spiral_slow | star_slow | star_round_slow | mean |
|---|---|---|---|---|---|
| lab8 | 0.21 | 0.11 | 0.27 | 0.17 | 0.19 |
| lab8_tuned | 0.04 | 0.02 | 0.05 | 0.03 | 0.03 |
| rl_lab8 | 0.00 | 0.01 | 0.01 | 0.00 | 0.01 |
| rl_lab8_op | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| rl_lab8_smo | 0.21 | 0.19 | 0.23 | 0.19 | 0.21 |
| pp | 0.77 | 0.24 | 2.21 | 0.90 | 1.03 |
| pp_tuned | 0.09 | 0.06 | 0.92 | 0.10 | 0.29 |
| rl_pp | 0.04 | 0.01 | 0.74 | 0.07 | 0.21 |
| rl_pp_op | 0.02 | 0.02 | 0.72 | 0.03 | 0.20 |
| rl_pp_smo | 0.31 | 0.33 | 0.88 | 0.31 | 0.46 |

## slow paths (fit the real wheel speed), real-like

| controller | sine_slow | spiral_slow | star_slow | star_round_slow | mean |
|---|---|---|---|---|---|
| lab8 | 1.07 | 0.30 | 1.58 | 0.85 | 0.95 |
| lab8_tuned | 0.25 | 0.15 | 0.39 | 0.29 | 0.27 |
| rl_lab8 | 0.36 | 0.30 | 0.36 | 0.42 | 0.36 |
| rl_lab8_op | 0.34 | 0.35 | 0.41 | 0.38 | 0.37 |
| rl_lab8_smo | 0.69 | 0.28 | 1.01 | 0.59 | 0.64 |
| pp | 1.27 | 0.43 | 2.73 | 1.14 | 1.39 |
| pp_tuned | 0.86 | 0.65 | 2.81 | 1.43 | 1.44 |
| rl_pp | 0.42 | 0.37 | 1.23 | 0.45 | 0.62 |
| rl_pp_op | 0.50 | 0.48 | 1.16 | 0.47 | 0.65 |
| rl_pp_smo | 0.43 | 0.35 | 1.23 | 0.44 | 0.61 |
