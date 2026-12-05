# RL residual on Lab 8 (PPO) vs Lab 8 and pure pursuit

Error of the point 0.10 m ahead of the robot vs the reference (cm), MuJoCo Burger, v clipped at 0.22 m/s, w at 2.0 rad/s for both. The RL policy never saw these trajectories.

| trajectory | controller | RMS err | max err | final err | shape (contour) err | at v/w limit % |
|---|---|---|---|---|---|---|
| eight | Lab 8 (k=1, l=0.10) | 0.22 | 0.75 | 0.00 | 0.20 | 0.0 |
| eight | pure pursuit (tau=0.4, kv=4.0) | 0.15 | 0.50 | 0.07 | 0.14 | 0.0 |
| eight | RL residual on Lab 8 | 0.02 | 0.07 | 0.00 | 0.02 | 0.0 |
| star | Lab 8 (k=1, l=0.10) | 0.53 | 1.79 | 0.01 | 0.30 | 0.3 |
| star | pure pursuit (tau=0.4, kv=4.0) | 4.76 | 13.32 | 6.41 | 1.49 | 31.8 |
| star | RL residual on Lab 8 | 0.24 | 1.44 | 0.00 | 0.09 | 7.4 |
| sine | Lab 8 (k=1, l=0.10) | 0.32 | 0.66 | 0.00 | 0.30 | 0.0 |
| sine | pure pursuit (tau=0.4, kv=4.0) | 0.61 | 2.62 | 0.31 | 0.37 | 0.0 |
| sine | RL residual on Lab 8 | 0.02 | 0.07 | 0.00 | 0.02 | 0.0 |
| spiral | Lab 8 (k=1, l=0.10) | 0.12 | 0.55 | 0.00 | 0.12 | 0.0 |
| spiral | pure pursuit (tau=0.4, kv=4.0) | 0.19 | 0.95 | 0.28 | 0.14 | 0.0 |
| spiral | RL residual on Lab 8 | 0.01 | 0.06 | 0.00 | 0.01 | 0.0 |

Average RMS: Lab 8 (k=1, l=0.10) 0.30 cm, pure pursuit (tau=0.4, kv=4.0) 1.43 cm, RL residual on Lab 8 0.07 cm
