# Does the RL correction help? Head-to-head in MuJoCo

RMS error of the point 0.10 m ahead of the robot (cm). Each pair runs on the same paths in the same simulator (MuJoCo), with the same limits. None of these paths were used for training. Wins = % of paths where the RL version has the lower error. Made by `sim/check_residual.py`.

## Lab 8 vs RL + Lab 8

**The four shared trajectories**

| trajectory | Lab 8 | RL + Lab 8 | change | Lab 8 worst moment | RL + Lab 8 worst moment |
|---|---|---|---|---|---|
| eight | 0.22 | **0.02** | -93% | 0.75 | 0.07 |
| star | 0.53 | **0.24** | -55% | 1.79 | 1.44 |
| sine | 0.32 | **0.02** | -93% | 0.66 | 0.07 |
| spiral | 0.12 | **0.01** | -89% | 0.55 | 0.06 |
| **average** | 0.30 | **0.07** | -76% | | |

**100 new random paths, by kind of path (20 each)**

| kind of path | Lab 8 | RL + Lab 8 | change | wins |
|---|---|---|---|---|
| figure8 | 0.19 | **0.01** | -93% | 100% |
| random | 0.51 | **0.19** | -63% | 100% |
| tight | 0.67 | **0.28** | -58% | 100% |
| sine | 0.34 | **0.03** | -92% | 100% |
| spiral | 0.14 | **0.01** | -91% | 100% |
| **all 100** | 0.37 | **0.10** | -72% | 100% |

**How hard the RL correction works** (along the shared trajectories): average size of the correction as a fraction of its limit (|dv| ≤ 0.05 m/s, |dw| ≤ 0.5 rad/s), and % of steps where it is at ≥ 90% of its limit.

| trajectory | dv / limit | dw / limit | steps near limit |
|---|---|---|---|
| eight | 0.04 | 0.02 | 0% |
| star | 0.11 | 0.07 | 3% |
| sine | 0.07 | 0.05 | 0% |
| spiral | 0.03 | 0.01 | 0% |

## Pure pursuit vs RLPP (RL + pure pursuit)

**The four shared trajectories**

| trajectory | pure pursuit | RLPP | change | pure pursuit worst moment | RLPP worst moment |
|---|---|---|---|---|---|
| eight | 0.15 | **0.02** | -86% | 0.50 | 0.11 |
| star | 4.76 | **2.11** | -56% | 13.32 | 6.28 |
| sine | 0.61 | **0.04** | -94% | 2.62 | 0.25 |
| spiral | 0.19 | **0.02** | -88% | 0.95 | 0.08 |
| **average** | 1.43 | **0.55** | -62% | | |

**100 new random paths, by kind of path (20 each)**

| kind of path | pure pursuit | RLPP | change | wins |
|---|---|---|---|---|
| figure8 | 0.09 | **0.02** | -77% | 100% |
| random | 4.58 | **1.71** | -63% | 100% |
| tight | 5.55 | **2.15** | -61% | 100% |
| sine | 1.39 | **0.21** | -85% | 100% |
| spiral | 0.15 | **0.03** | -79% | 100% |
| **all 100** | 2.35 | **0.82** | -65% | 100% |

**How hard the RL correction works** (along the shared trajectories): average size of the correction as a fraction of its limit (|dv| ≤ 0.05 m/s, |dw| ≤ 0.5 rad/s), and % of steps where it is at ≥ 90% of its limit.

| trajectory | dv / limit | dw / limit | steps near limit |
|---|---|---|---|
| eight | 0.05 | 0.08 | 0% |
| star | 0.09 | 0.14 | 7% |
| sine | 0.07 | 0.20 | 5% |
| spiral | 0.04 | 0.10 | 0% |

Run time 452 s.
