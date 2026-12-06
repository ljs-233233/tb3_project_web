# What makes a trajectory hard? The four shared trajectories

Made by `sim/analyze_difficulty.py`. Errors: the point 0.10 m ahead of the robot vs the reference (cm).

## 1. What each trajectory asks of the robot

| | eight | star | sine | spiral |
|---|---|---|---|---|
| duration (s) | 24 | 75 | 21 | 38 |
| path length (m) | 3.9 | 12.7 | 3.2 | 6.1 |
| mean speed (m/s) | 0.159 | 0.170 | 0.153 | 0.160 |
| tightest turn radius (m) | 0.132 | 0.014 | 0.059 | 0.103 |
| max turn rate (rad/s) | 0.91 | 1.50 | 1.39 | 1.05 |
| RMS acceleration (m/s²) | 0.105 | 0.102 | 0.120 | 0.084 |
| max acceleration (m/s²) | 0.611 | 0.611 | 0.611 | 0.555 |
| RMS jerk (m/s³) | 0.52 | 0.58 | 0.65 | 0.38 |
| max jerk (m/s³) | 5.54 | 5.54 | 5.54 | 5.12 |
| RMS angular accel (rad/s²) | 0.31 | 0.91 | 0.68 | 0.35 |
| max angular accel (rad/s²) | 0.7 | 13.9 | 1.5 | 7.0 |
| time with wheels > 80% of limit | 97% | 88% | 97% | 98% |
| bends (turn direction changes) | 1 | 0 | 6 | 0 |

## 2. RMS error of each controller

**MuJoCo**

| controller | eight | star | sine | spiral |
|---|---|---|---|---|
| Lab 8 | 0.22 | 0.53 | 0.32 | 0.12 |
| pure pursuit | 0.15 | 4.76 | 0.61 | 0.19 |
| pure RL | 0.04 | 0.18 | 0.05 | 0.04 |
| RL residual on Lab 8 | 0.02 | 0.24 | 0.02 | 0.01 |
| RL residual on pure pursuit | 0.02 | 2.11 | 0.04 | 0.02 |

**ideal**

| controller | eight | star | sine | spiral |
|---|---|---|---|---|
| Lab 8 | 0.09 | 0.33 | 0.15 | 0.03 |
| pure pursuit | 0.13 | 4.79 | 0.56 | 0.20 |
| pure RL | 0.26 | 0.22 | 0.26 | 0.25 |
| RL residual on Lab 8 | 0.17 | 0.22 | 0.15 | 0.17 |
| RL residual on pure pursuit | 0.14 | 2.23 | 0.11 | 0.16 |

**delay 100 ms**

| controller | eight | star | sine | spiral |
|---|---|---|---|---|
| Lab 8 | 0.61 | 1.37 | 0.95 | 0.22 |
| pure pursuit | 0.35 | 4.12 | 0.91 | 0.25 |
| pure RL | 0.92 | 0.99 | 0.94 | 1.01 |
| RL residual on Lab 8 | 0.58 | 0.66 | 0.56 | 0.58 |
| RL residual on pure pursuit | 0.60 | 2.18 | 0.54 | 0.60 |

## 3. What predicts the error? Correlation (over every time step) between the error and each demand

Each demand is averaged over the preceding 0.5 s (the error builds up after the demand). 1 = the error rises exactly with it, 0 = unrelated. These are weak (|r| < 0.6): no single demand explains the error step by step. `difficulty.png` shows why: the error is a steady offset while cruising plus short spikes right after sudden changes in demand (start, stop, the star's corners).

| controller | simulator | speed | accel | jerk | turn_rate | ang_accel | curvature | wheel |
|---|---|---|---|---|---|---|---|---|
| Lab 8 | MuJoCo | -0.00 | 0.09 | **0.24** | -0.06 | 0.17 | 0.03 | -0.09 |
| pure pursuit | MuJoCo | **0.20** | -0.21 | -0.05 | -0.23 | -0.10 | -0.13 | 0.06 |
| pure RL | MuJoCo | **0.21** | -0.17 | -0.06 | -0.23 | -0.07 | -0.16 | 0.08 |
| RL residual on Lab 8 | MuJoCo | **0.13** | -0.14 | -0.05 | -0.15 | -0.07 | -0.11 | 0.04 |
| RL residual on pure pursuit | MuJoCo | **0.20** | -0.19 | -0.05 | -0.23 | -0.09 | -0.16 | 0.07 |
| Lab 8 | ideal | -0.03 | 0.09 | **0.22** | -0.02 | 0.17 | 0.05 | -0.09 |
| pure pursuit | ideal | **0.19** | -0.21 | -0.06 | -0.22 | -0.10 | -0.13 | 0.06 |
| pure RL | ideal | -0.46 | 0.39 | 0.16 | **0.55** | 0.26 | 0.38 | -0.12 |
| RL residual on Lab 8 | ideal | -0.04 | -0.00 | -0.05 | **0.08** | -0.02 | 0.05 | 0.04 |
| RL residual on pure pursuit | ideal | **0.19** | -0.17 | -0.05 | -0.22 | -0.10 | -0.16 | 0.06 |
| Lab 8 | delay 100 ms | -0.17 | 0.26 | **0.38** | 0.11 | 0.33 | 0.17 | -0.18 |
| pure pursuit | delay 100 ms | **0.15** | -0.12 | 0.02 | -0.18 | -0.02 | -0.08 | 0.02 |
| pure RL | delay 100 ms | -0.29 | 0.25 | 0.12 | **0.38** | 0.24 | 0.30 | -0.04 |
| RL residual on Lab 8 | delay 100 ms | -0.02 | **0.20** | 0.16 | 0.02 | 0.15 | 0.04 | -0.01 |
| RL residual on pure pursuit | delay 100 ms | **0.19** | -0.14 | -0.04 | -0.21 | -0.05 | -0.14 | 0.08 |

## 4. Ranking (MuJoCo, hardest first)

Score = each controller's error on the trajectory divided by its average over the four, averaged over controllers.

| rank | trajectory | score |
|---|---|---|
| 1 | star | 2.90 |
| 2 | sine | 0.50 |
| 3 | eight | 0.33 |
| 4 | spiral | 0.26 |
