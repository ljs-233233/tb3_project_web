# Lab 8 controller on the shared trajectories (simulation)

Error of the point l = 0.1 m ahead of the robot vs the reference, in cm. v clipped at 0.22 m/s, w at 2.0 rad/s. Run time 52 s.

## defaults (k=1.0, MuJoCo)

| trajectory | duration s | RMS err | max err | final err | shape (contour) err | at v/w limit % |
|---|---|---|---|---|---|---|
| eight | 24.3 | 0.22 | 0.75 | 0.00 | 0.20 | 0.0 |
| star | 74.8 | 0.53 | 1.79 | 0.01 | 0.30 | 0.3 |
| sine | 21.0 | 0.32 | 0.66 | 0.00 | 0.30 | 0.0 |
| spiral | 38.0 | 0.12 | 0.55 | 0.00 | 0.12 | 0.0 |

## defaults (k=1.0, ideal model)

| trajectory | duration s | RMS err | max err | final err | shape (contour) err | at v/w limit % |
|---|---|---|---|---|---|---|
| eight | 24.3 | 0.09 | 0.33 | 0.00 | 0.09 | 0.0 |
| star | 74.8 | 0.33 | 1.34 | 0.00 | 0.18 | 0.1 |
| sine | 21.0 | 0.15 | 0.31 | 0.00 | 0.15 | 0.0 |
| spiral | 38.0 | 0.03 | 0.35 | 0.00 | 0.03 | 0.0 |

## best k=8.0 (MuJoCo)

| trajectory | duration s | RMS err | max err | final err | shape (contour) err | at v/w limit % |
|---|---|---|---|---|---|---|
| eight | 24.3 | 0.05 | 0.33 | 0.00 | 0.05 | 0.0 |
| star | 74.8 | 0.29 | 1.52 | 0.00 | 0.12 | 6.8 |
| sine | 21.0 | 0.07 | 0.37 | 0.00 | 0.06 | 0.0 |
| spiral | 38.0 | 0.03 | 0.32 | 0.00 | 0.03 | 0.0 |

## Average RMS error over the 4 trajectories, by gain k (MuJoCo)

| k | 0.25 | 0.5 | 1.0 | 2.0 | 3.0 | 5.0 | 8.0 |
|---|---|---|---|---|---|---|---|
| RMS cm | 0.65 | 0.45 | 0.30 | 0.20 | 0.16 | 0.13 | 0.11 |
