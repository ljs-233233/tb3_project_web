# Gazebo: Lab 8, pure pursuit, old, v3 and v4 (late-data) residual RL (one session, 4 test paths)

Error of the point 0.10 m ahead of the robot vs x(t), y(t); jitter = mean |change of w| per 50 ms step (the zigzag measure).

| controller | eight | star | sine | spiral | average |
|---|---|---|---|---|---|
| **RMS error cm** | | | | | |
| Lab 8 | 0.39 | 0.77 | 0.64 | 0.23 | 0.51 |
| old RL + Lab 8 | 0.54 | 0.49 | 0.41 | 0.53 | 0.49 |
| v3 RL + Lab 8 | 0.21 | 0.23 | 0.18 | 0.17 | 0.20 |
| v4 RL + Lab 8 (late data) | 0.43 | 0.44 | 0.39 | 0.25 | 0.38 |
| pure pursuit | 0.31 | 2.35 | 0.71 | 0.27 | 0.91 |
| old RLPP | 0.21 | 1.32 | 0.22 | 0.23 | 0.50 |
| v3 RLPP | 0.69 | 1.30 | 0.55 | 0.72 | 0.82 |
| v4 RLPP (late data) | 0.35 | 1.42 | 0.37 | 0.37 | 0.63 |
| **turn-command jitter rad/s per step** | | | | | |
| Lab 8 | 0.011 | 0.014 | 0.025 | 0.004 | 0.014 |
| old RL + Lab 8 | 0.279 | 0.288 | 0.258 | 0.312 | 0.284 |
| v3 RL + Lab 8 | 0.072 | 0.069 | 0.098 | 0.050 | 0.072 |
| v4 RL + Lab 8 (late data) | 0.012 | 0.014 | 0.025 | 0.004 | 0.014 |
| pure pursuit | 0.016 | 0.025 | 0.036 | 0.007 | 0.021 |
| old RLPP | 0.121 | 0.086 | 0.134 | 0.160 | 0.125 |
| v3 RLPP | 0.362 | 0.288 | 0.305 | 0.391 | 0.336 |
| v4 RLPP (late data) | 0.025 | 0.029 | 0.050 | 0.012 | 0.029 |
