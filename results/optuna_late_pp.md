# Optuna search: RLPP (RL + pure pursuit) (late position data)

16 trials, 8e+06 training steps each, new dataset (tb3sim/dataset.py), trained with late position data (train_rl.py --late). Scored on 50 tuning paths never used for training: score = mean of the RMS error in MuJoCo (fresh pose) and in the Gazebo-like stand-in (controller runs twice per 100 ms tick on a 50 ms old pose) + 20 x turn-command jitter above 1.3x the base controller's (lower is better).

Base controller alone: MuJoCo 1.481 cm, Gazebo-like late 1.731 cm, jitter 0.024 rad/s per step (score 1.606).

**Best: trial 13**, score 0.649: dv = 0.0472, dw = 0.579, smooth = 0.00785, lr = 0.000336, hidden = 256

| trial | score | MuJoCo RMS cm | Gazebo-like late RMS cm | Gazebo-like late jitter | dv m/s | dw rad/s | smooth | lr | hidden |
|---|---|---|---|---|---|---|---|---|---|
| 13 | 0.649 | 0.598 | 0.665 | 0.032 | 0.047 | 0.579 | 0.00785 | 3.36e-04 | 256 |
| 7 | 0.693 | 0.709 | 0.677 | 0.031 | 0.041 | 0.488 | 0.00657 | 1.68e-04 | 256 |
| 12 | 0.714 | 0.743 | 0.684 | 0.028 | 0.038 | 0.505 | 0.0249 | 2.18e-04 | 256 |
| 11 | 0.720 | 0.712 | 0.728 | 0.025 | 0.029 | 0.500 | 0.0441 | 1.54e-04 | 256 |
| 4 | 0.779 | 0.785 | 0.687 | 0.033 | 0.028 | 0.499 | 0.0049 | 1.22e-04 | 256 |
| 15 | 0.826 | 0.764 | 0.888 | 0.031 | 0.040 | 0.412 | 0.00346 | 9.91e-04 | 256 |
| 1 (big limit, strong smoothing) | 0.833 | 0.843 | 0.824 | 0.021 | 0.040 | 0.434 | 0.883 | 6.30e-04 | 256 |
| 14 | 0.860 | 0.874 | 0.847 | 0.024 | 0.044 | 0.340 | 0.00418 | 1.04e-04 | 256 |
| 2 | 0.883 | 0.928 | 0.838 | 0.022 | 0.027 | 0.296 | 0.193 | 3.51e-04 | 256 |
| 10 | 0.937 | 1.019 | 0.855 | 0.021 | 0.056 | 0.218 | 0.0551 | 1.55e-04 | 256 |
| 0 (v2 setup) | 1.075 | 1.146 | 1.003 | 0.022 | 0.020 | 0.150 | 0.1 | 3.00e-04 | 256 |
| 5 | 1.159 | 1.104 | 1.214 | 0.023 | 0.016 | 0.121 | 0.00337 | 4.75e-04 | 256 |
| 8 | 1.166 | 1.229 | 1.103 | 0.022 | 0.051 | 0.095 | 0.0654 | 1.01e-04 | 256 |
| 9 | 1.187 | 1.105 | 1.269 | 0.023 | 0.013 | 0.167 | 0.00446 | 1.26e-04 | 256 |
| 3 | 1.277 | 1.221 | 1.333 | 0.030 | 0.022 | 0.459 | 2.33 | 2.42e-04 | 128 |
| 6 | 1.973 | 1.898 | 2.049 | 0.026 | 0.011 | 0.115 | 2.51 | 1.03e-04 | 256 |

Which settings mattered most (Optuna fANOVA importance): smooth 0.63, dv 0.18, dw 0.17, lr 0.01, hidden 0.01
