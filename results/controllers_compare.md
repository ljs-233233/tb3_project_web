# Lab 8 vs pure pursuit vs RL (pure and residual)

Error of the point 0.10 m ahead of the robot vs the reference (cm), on the four shared trajectories. v clipped at 0.22 m/s, w at 2.0 rad/s for every controller. The RL policies never saw these trajectories. Made by `sim/benchmark_controllers.py`.

## MuJoCo (MJX): RMS error per trajectory

| controller | eight | star | sine | spiral | average | max err (worst) | at v/w limit % |
|---|---|---|---|---|---|---|---|
| Lab 8 (k=1) | 0.22 | 0.53 | 0.32 | 0.12 | **0.30** | 1.79 | 0.1 |
| Lab 8 (k=8, tuned) | 0.05 | 0.29 | 0.07 | 0.03 | **0.11** | 1.52 | 1.7 |
| pure pursuit (tau=0.4, kv=4) | 0.15 | 4.76 | 0.61 | 0.19 | **1.43** | 13.32 | 7.9 |
| pure pursuit (tau=0.4, kv=8, tuned) | 0.13 | 4.67 | 0.58 | 0.18 | **1.39** | 13.23 | 8.3 |
| pure RL | 0.04 | 0.18 | 0.05 | 0.04 | **0.08** | 1.05 | 2.0 |
| RL residual on Lab 8 | 0.02 | 0.24 | 0.02 | 0.01 | **0.07** | 1.44 | 1.9 |
| RL residual on pure pursuit | 0.02 | 2.10 | 0.04 | 0.02 | **0.55** | 6.28 | 4.6 |

## Robustness: average RMS over the 4 trajectories, by simulator

Delay = commands applied that many ms late, plus a 25 ms wheel lag (ideal unicycle otherwise). A ROS loop has some delay that the MuJoCo training model does not.

| controller | MuJoCo | ideal | delay 50 ms | delay 100 ms | delay 150 ms |
|---|---|---|---|---|---|
| Lab 8 (k=1) | 0.30 | 0.15 | 0.50 | 0.79 | 1.10 |
| Lab 8 (k=8, tuned) | 0.11 | 0.07 | 0.15 | 0.29 | 5.76 |
| pure pursuit (tau=0.4, kv=4) | 1.43 | 1.42 | 1.38 | 1.41 | 1.57 |
| pure pursuit (tau=0.4, kv=8, tuned) | 1.39 | 1.42 | 1.28 | 1.20 | 1.66 |
| pure RL | 0.08 | 0.25 | 0.32 | 0.96 | 1.67 |
| RL residual on Lab 8 | 0.07 | 0.18 | 0.18 | 0.59 | 1.11 |
| RL residual on pure pursuit | 0.55 | 0.66 | 0.55 | 0.98 | 1.58 |

## Star only (sharp corners)

| controller | MuJoCo | ideal | delay 50 ms | delay 100 ms | delay 150 ms |
|---|---|---|---|---|---|
| Lab 8 (k=1) | 0.53 | 0.33 | 0.87 | 1.37 | 1.95 |
| Lab 8 (k=8, tuned) | 0.29 | 0.22 | 0.30 | 0.58 | 18.63 |
| pure pursuit (tau=0.4, kv=4) | 4.76 | 4.79 | 4.33 | 4.12 | 4.27 |
| pure pursuit (tau=0.4, kv=8, tuned) | 4.67 | 4.82 | 4.04 | 3.45 | 4.74 |
| pure RL | 0.18 | 0.22 | 0.25 | 0.98 | 1.94 |
| RL residual on Lab 8 | 0.24 | 0.22 | 0.25 | 0.65 | 1.51 |
| RL residual on pure pursuit | 2.10 | 2.23 | 2.04 | 2.18 | 2.34 |

Tuned gains: best of k in [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0] for Lab 8 and of 40 (tau, kv) pairs for pure pursuit, by average RMS in MuJoCo. Run time 192 s.
