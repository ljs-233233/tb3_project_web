# Gazebo: Lab 8, pure pursuit, old and v3 residual RL (one session, 4 test paths)

Error of the point 0.10 m ahead of the robot vs x(t), y(t); jitter = mean |change of w| per 50 ms step (the zigzag measure).

| controller | eight | star | sine | spiral | average |
|---|---|---|---|---|---|
| **RMS error cm** | | | | | |
| Lab 8 | 0.39 | 0.77 | 0.64 | 0.23 | 0.51 |
| old RL + Lab 8 | 0.52 | 0.50 | 0.51 | 0.57 | 0.53 |
| v3 RL + Lab 8 | 0.23 | 0.22 | 0.20 | 0.17 | 0.20 |
| pure pursuit | 0.31 | 2.32 | 0.68 | 0.26 | 0.90 |
| old RLPP | 0.20 | 1.31 | 0.21 | 0.19 | 0.48 |
| v3 RLPP | 0.67 | 1.31 | 0.51 | 0.69 | 0.80 |
| **turn-command jitter rad/s per step** | | | | | |
| Lab 8 | 0.011 | 0.014 | 0.025 | 0.004 | 0.014 |
| old RL + Lab 8 | 0.292 | 0.283 | 0.295 | 0.318 | 0.297 |
| v3 RL + Lab 8 | 0.158 | 0.067 | 0.119 | 0.037 | 0.095 |
| pure pursuit | 0.016 | 0.024 | 0.035 | 0.006 | 0.020 |
| old RLPP | 0.129 | 0.087 | 0.131 | 0.134 | 0.120 |
| v3 RLPP | 0.356 | 0.324 | 0.300 | 0.369 | 0.337 |
