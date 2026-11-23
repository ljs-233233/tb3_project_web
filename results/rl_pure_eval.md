# Pure RL (PPO) vs Lab 8

Error of the point 0.10 m ahead of the robot vs the reference (cm), MuJoCo Burger, v clipped at 0.22 m/s, w at 2.0 rad/s for both. The RL policy never saw these trajectories.

| trajectory | controller | RMS err | max err | final err | shape (contour) err | at v/w limit % |
|---|---|---|---|---|---|---|
| eight | Lab 8 (k=1, l=0.10) | 0.22 | 0.75 | 0.00 | 0.20 | 0.0 |
| eight | pure RL | 0.04 | 0.09 | 0.02 | 0.04 | 0.0 |
| star | Lab 8 (k=1, l=0.10) | 0.53 | 1.79 | 0.01 | 0.30 | 0.2 |
| star | pure RL | 0.18 | 1.05 | 0.02 | 0.11 | 7.9 |
| sine | Lab 8 (k=1, l=0.10) | 0.32 | 0.66 | 0.00 | 0.30 | 0.0 |
| sine | pure RL | 0.05 | 0.12 | 0.02 | 0.05 | 0.0 |
| spiral | Lab 8 (k=1, l=0.10) | 0.12 | 0.55 | 0.00 | 0.12 | 0.0 |
| spiral | pure RL | 0.04 | 0.06 | 0.02 | 0.04 | 0.0 |

Average RMS: Lab 8 0.30 cm, pure RL 0.08 cm
