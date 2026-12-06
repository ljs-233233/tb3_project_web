# Optuna search: RL + Lab 8 (late position data)

16 trials, 8e+06 training steps each, new dataset (tb3sim/dataset.py), trained with late position data (train_rl.py --late). Scored on 50 tuning paths never used for training: score = mean of the RMS error in MuJoCo (fresh pose) and in the Gazebo-like stand-in (controller runs twice per 100 ms tick on a 50 ms old pose) + 20 x turn-command jitter above 1.3x the base controller's (lower is better).

Base controller alone: MuJoCo 0.260 cm, Gazebo-like late 0.767 cm, jitter 0.017 rad/s per step (score 0.513).

**Best: trial 15**, score 0.383: dv = 0.029, dw = 0.0841, smooth = 0.0396, lr = 0.000598, hidden = 256

| trial | score | MuJoCo RMS cm | Gazebo-like late RMS cm | Gazebo-like late jitter | dv m/s | dw rad/s | smooth | lr | hidden |
|---|---|---|---|---|---|---|---|---|---|
| 15 | 0.383 | 0.395 | 0.371 | 0.017 | 0.029 | 0.084 | 0.0396 | 5.98e-04 | 256 |
| 13 | 0.403 | 0.384 | 0.422 | 0.017 | 0.029 | 0.054 | 0.0154 | 2.21e-04 | 256 |
| 14 | 0.405 | 0.383 | 0.428 | 0.017 | 0.035 | 0.079 | 0.0161 | 4.67e-04 | 256 |
| 10 | 0.423 | 0.501 | 0.346 | 0.017 | 0.030 | 0.067 | 0.0228 | 1.80e-04 | 256 |
| 9 | 0.425 | 0.541 | 0.309 | 0.017 | 0.053 | 0.136 | 0.071 | 1.29e-04 | 256 |
| 7 | 0.428 | 0.571 | 0.285 | 0.018 | 0.054 | 0.195 | 0.257 | 1.79e-04 | 256 |
| 0 (v2 setup) | 0.433 | 0.630 | 0.237 | 0.017 | 0.020 | 0.150 | 0.1 | 3.00e-04 | 256 |
| 1 (big limit, strong smoothing) | 0.435 | 0.648 | 0.222 | 0.016 | 0.040 | 0.434 | 0.883 | 6.30e-04 | 256 |
| 12 | 0.447 | 0.483 | 0.412 | 0.017 | 0.037 | 0.059 | 0.00305 | 2.06e-04 | 256 |
| 6 | 0.448 | 0.406 | 0.489 | 0.019 | 0.015 | 0.145 | 0.00331 | 1.99e-04 | 256 |
| 11 | 0.460 | 0.474 | 0.447 | 0.017 | 0.035 | 0.080 | 0.0102 | 1.14e-04 | 256 |
| 2 | 0.465 | 0.653 | 0.278 | 0.017 | 0.027 | 0.296 | 0.193 | 3.51e-04 | 256 |
| 5 | 0.477 | 0.402 | 0.553 | 0.017 | 0.013 | 0.065 | 0.166 | 6.51e-04 | 256 |
| 4 | 0.809 | 0.649 | 0.270 | 0.040 | 0.028 | 0.499 | 0.0049 | 1.22e-04 | 256 |
| 8 | 1.461 | 1.381 | 1.440 | 0.025 | 0.051 | 0.129 | 1.38 | 1.28e-04 | 256 |
| 3 | 2.939 | 1.790 | 1.832 | 0.079 | 0.022 | 0.459 | 2.33 | 2.42e-04 | 128 |

Which settings mattered most (Optuna fANOVA importance): dv 0.90, smooth 0.04, dw 0.04, lr 0.02, hidden 0.00
