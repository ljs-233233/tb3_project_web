# RL residual on pure pursuit (PPO) vs Lab 8 and pure pursuit (terrain-trained, flat test)

Error of the point 0.10 m ahead of the robot vs the reference (cm), MuJoCo Burger, v clipped at 0.22 m/s, w at 2.0 rad/s for both. The RL policy never saw these trajectories.

| trajectory | controller | RMS err | max err | final err | shape (contour) err | at v/w limit % |
|---|---|---|---|---|---|---|
| eight | Lab 8 (k=1, l=0.10) | 0.14 | 0.42 | 0.00 | 0.14 | 0.0 |
| eight | pure pursuit (tau=0.4, kv=4.0) | 0.13 | 0.38 | 0.01 | 0.13 | 0.0 |
| eight | RL residual on pure pursuit | 0.03 | 0.17 | 0.01 | 0.03 | 0.0 |
| star | Lab 8 (k=1, l=0.10) | 0.45 | 1.28 | 0.02 | 0.26 | 0.0 |
| star | pure pursuit (tau=0.4, kv=4.0) | 5.44 | 11.58 | 0.67 | 1.83 | 43.6 |
| star | RL residual on pure pursuit | 2.61 | 6.49 | 0.01 | 0.63 | 28.7 |
| sine | Lab 8 (k=1, l=0.10) | 0.17 | 0.38 | 0.00 | 0.17 | 0.0 |
| sine | pure pursuit (tau=0.4, kv=4.0) | 0.56 | 2.47 | 0.31 | 0.35 | 0.0 |
| sine | RL residual on pure pursuit | 0.05 | 0.19 | 0.01 | 0.05 | 0.0 |
| spiral | Lab 8 (k=1, l=0.10) | 0.11 | 0.33 | 0.00 | 0.11 | 0.0 |
| spiral | pure pursuit (tau=0.4, kv=4.0) | 0.19 | 0.93 | 0.25 | 0.14 | 0.0 |
| spiral | RL residual on pure pursuit | 0.03 | 0.14 | 0.01 | 0.03 | 0.0 |

Average RMS: Lab 8 (k=1, l=0.10) 0.22 cm, pure pursuit (tau=0.4, kv=4.0) 1.58 cm, RL residual on pure pursuit 0.68 cm
