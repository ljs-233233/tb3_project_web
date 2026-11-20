# Lab 8 baseline: 200 test trajectories per family

Wall time 4516 s for 774 robot-hours simulated. Errors are of the robot center unless stated.

## lab8 code, defaults: k1=k2=1.0, l=0.1, sim=mjx

| family | duration s | RMS err cm | p95 RMS cm | max err cm | contour RMS cm | final err cm | offset-point RMS cm | v/w saturated % |
|---|---|---|---|---|---|---|---|---|
| lab8_bezier | 14.6 | 10.12 | 10.12 | 10.62 | 2.06 | 10.00 | 0.21 | 0.0 |
| lab8_straight | 14.8 | 10.12 | 10.13 | 10.61 | 2.08 | 10.00 | 0.23 | 0.0 |
| figure8 | 31.1 | 10.13 | 10.14 | 10.75 | 1.27 | 10.00 | 0.19 | 0.0 |
| random | 47.1 | 10.24 | 10.30 | 11.74 | 1.60 | 10.00 | 0.53 | 0.4 |
| tight | 50.4 | 10.29 | 10.36 | 12.01 | 1.56 | 10.00 | 0.66 | 0.9 |
| limits | 42.0 | 14.48 | 15.74 | 18.41 | 1.73 | 10.00 | 5.00 | 80.7 |

## lab8 code, tuned: k1=k2=0.5, l=0.02, sim=mjx

| family | duration s | RMS err cm | p95 RMS cm | max err cm | contour RMS cm | final err cm | offset-point RMS cm | v/w saturated % |
|---|---|---|---|---|---|---|---|---|
| lab8_bezier | 14.6 | 2.48 | 2.64 | 3.45 | 0.35 | 2.00 | 0.57 | 1.3 |
| lab8_straight | 14.8 | 2.84 | 3.23 | 5.02 | 0.45 | 2.00 | 1.06 | 4.2 |
| figure8 | 31.1 | 2.23 | 2.24 | 2.81 | 0.30 | 2.00 | 0.27 | 0.0 |
| random | 47.1 | 4.86 | 7.77 | 14.21 | 0.69 | 2.00 | 3.47 | 14.9 |
| tight | 50.4 | 6.29 | 8.36 | 17.58 | 0.87 | 2.00 | 4.95 | 24.1 |
| limits | 42.0 | 12.15 | 15.89 | 20.60 | 1.46 | 2.00 | 10.50 | 89.0 |

## center-tracking, tuned: k1=k2=2.0, l=0.05, sim=mjx

| family | duration s | RMS err cm | p95 RMS cm | max err cm | contour RMS cm | final err cm | offset-point RMS cm | v/w saturated % |
|---|---|---|---|---|---|---|---|---|
| lab8_bezier | 14.6 | 0.40 | 0.53 | 1.60 | 0.19 | 0.20 | - | 2.2 |
| lab8_straight | 14.8 | 1.05 | 1.63 | 4.16 | 0.48 | 0.20 | - | 5.7 |
| figure8 | 31.1 | 0.12 | 0.14 | 0.64 | 0.10 | 0.18 | - | 0.0 |
| random | 47.1 | 0.18 | 0.20 | 0.66 | 0.15 | 0.14 | - | 0.0 |
| tight | 50.4 | 0.19 | 0.22 | 0.69 | 0.14 | 0.13 | - | 0.0 |
| limits | 42.0 | 3.73 | 4.77 | 6.06 | 0.52 | 0.15 | - | 95.1 |

## center-tracking, kinematic model: k1=k2=2.0, l=0.05, sim=kinematic

| family | duration s | RMS err cm | p95 RMS cm | max err cm | contour RMS cm | final err cm | offset-point RMS cm | v/w saturated % |
|---|---|---|---|---|---|---|---|---|
| lab8_bezier | 14.6 | 0.34 | 0.45 | 1.38 | 0.18 | 0.00 | - | 1.7 |
| lab8_straight | 14.8 | 0.93 | 1.47 | 3.70 | 0.48 | 0.01 | - | 4.6 |
| figure8 | 31.1 | 0.05 | 0.06 | 0.31 | 0.04 | 0.00 | - | 0.0 |
| random | 47.1 | 0.08 | 0.10 | 0.32 | 0.07 | 0.00 | - | 0.0 |
| tight | 50.4 | 0.09 | 0.11 | 0.33 | 0.08 | 0.00 | - | 0.0 |
| limits | 42.0 | 2.93 | 3.77 | 4.82 | 0.47 | 0.00 | - | 93.9 |
