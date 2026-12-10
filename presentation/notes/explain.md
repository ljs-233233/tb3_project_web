# Explainer figures: test paths, robot, control laws (domain `explain`)

Regenerate everything: `python3 presentation/figures/fig_explain.py` (about a minute on CPU, ~20 s of it the
optional MuJoCo cross-check; deterministic). Only the no-words images: add `trajectories_bare` or
`robot_bare`. It reads only repo files and git history
(`git show 6c32ea0:policies/rl_lab8.npz`, `6c32ea0:policies/rl_pp.npz`, `6c32ea0:results/rl_*_training_log.csv`).
PNGs: `presentation/out/explain_*.png` (2x; the no-words `*_panels/` images and the robot `*_bare` images
are 4x, the robot ones cropped to the drawing). Tables: `presentation/data/explain_*.csv`.
Figure list with takeaways: `presentation/out/explain_manifest.json`.
**Fact table: `presentation/data/explain_facts.csv`** = the numbers below that no figure draws, recomputed on
every run (simulation cross-checks, MuJoCo check, residual-policy statistics, wheel-speed lags, rosbag speeds,
policy checkpoints vs training-log lengths).

| figure | slot | what it shows |
|---|---|---|
| explain_trajectories | full 1664x720 | the 5 shared paths at one scale, coloured by reference speed |
| explain_trajectories_bare | full 1664x720 | the same, no words (no names, colour bar, key or note); transparent |
| explain_trajectories_panels/<i>_<name> | per path, 4x | each path of the no-words version on its own, same scale |
| explain_demands | full 1664x720 | wheel speed each path needs over time vs 0.22 / 0.19 / 0.17 m/s |
| explain_wheel_limit | half 800x720 | measured vs commanded wheel speed, 58 real runs vs 20 Gazebo runs |
| explain_robot | full 1664x720 | Burger model: 3D render, dimensioned top and side views, tip angle |
| explain_robot_bare | cropped, 4x | render + top view of explain_robot with no words; the one label is "10 cm" (axle to tracked point); the track and caster lines stay unlabelled; transparent |
| explain_robot_bare_10cm_only | cropped, 4x | the same with the 10 cm dimension line only |
| explain_robot_bare_panels/<panel> | per panel, 4x | 1_render, 2_top, 2_top_10cm_only on their own, same scale |
| explain_offset_geometry | half 800x720 | Lab 8 point-offset law as a vector sketch + equations |
| explain_pure_pursuit | full 1664x720 | pure-pursuit geometry + simulated half star (Lab 8 vs pure pursuit), MuJoCo check as a note |
| explain_residual_idea | wide 1664x600 | first residual policy on the real robot: Lab 8 command, band, final command |

## Definitions used in every figure

- **Tracked point**: the point l = 0.10 m ahead of the wheel-axle midpoint, on the heading. The
  trajectory files describe the path of this point, and every controller is scored on it.
- **Tracking error**: distance between the tracked point (from the odometry pose) and the reference
  point at the same time; **RMS** over the reference duration (the node's `offset_point_rms_err_cm`;
  recomputed with `S.load_run` for every run quoted here: identical).
- **Wheel speed needed**: left/right rim speeds that keep the point exactly on the reference
  (`tb3sim.trajectories.point_wheel_speed`, zero-error command, half track 0.08 m).
- **Centre reference**: the path the axle midpoint must follow for the point to stay on the reference
  (zero dynamics of the point, `pure_pursuit.center_reference`). Pure pursuit tracks this path.
- **Residual band**: what a residual policy may add to its base controller: +-dv on v, +-dw on omega,
  then the usual clip (+-0.22 m/s, +-2.0 rad/s). "At a band edge" = within 1 mm/s or 0.01 rad/s of it.

## 1. The shared test paths (`trajectories/*.npz`, table: `data/explain_trajectories.csv`)

| path | duration | length | extent | top ref. speed | tightest radius | peak wheel need | wheel need > 0.19 m/s | centre backs up |
|---|---|---|---|---|---|---|---|---|
| eight | 24.25 s | 3.87 m | 1.17 x 1.17 m | 0.193 m/s | 0.132 m | 0.209 m/s | 46% of the time | never |
| sine | 20.90 s | 3.20 m | 2.40 x 0.51 m | 0.193 | 0.059 | 0.224 | 40% | never |
| spiral | 37.95 s | 6.07 m | 1.35 x 1.62 m | 0.179 | 0.103 | 0.193 | 57% | never |
| star (half size) | 42.35 s | 6.36 m | 1.36 x 0.91 m | 0.194 | 0.014 | 0.248 | 68% | 16.9% |
| star_round | 38.25 s | 6.39 m | 1.44 x 0.96 m | 0.194 | 0.098 | 0.248 | 68% | never |
| star_full (Dec 6 only) | 74.70 s | 12.73 m | 2.72 x 1.82 m | 0.194 | 0.014 | 0.248 | 80% | 11.8% |

(All values re-derived independently by integrating the zero dynamics with SciPy: same to the printed digits.
"Tightest radius" = speed / turn rate where the point moves faster than 0.02 m/s, as in
sim/analyze_difficulty.py. At the sharp star's corners the point slows below 1 mm/s while turning at
1.5 rad/s, i.e. it pivots almost in place; 0.014 m is only the bound set by that threshold.)

- Durations are (rows - 1) x 0.05 s; `python -m tb3sim.trajectories list` prints rows x 0.05 s
  (eight 24.3, sine 21.0, spiral 38.0, star 42.4, star_round 38.3, star_full 74.8 s), hence small
  differences from README / LAB_GUIDE numbers.
- Slow copies (`*_slow`): same shapes, retimed so that no wheel needs more than 0.17 m/s
  (`TJ.SLOW_WHEEL`). sine_slow 27.60 s, spiral_slow 43.10 s, star_slow 61.80 s, star_round_slow 55.75 s;
  peak wheel need 0.170 m/s for all four; eight has no slow copy.
- All 10 files are reproduced by `tb3sim.trajectories.shared_trajectory` to <= 6e-13 (checked).
- "star" is the half-size star (commit bdfc633, Dec 6 17:31). `results/difficulty.md` was last
  updated in 55e8085 (Dec 6 13:59), before the halving: its "star" column (75 s, 12.7 m) is the full star.
- star_round: same star with 10 cm round corners; its centre never reverses (min centre speed +0.015 m/s),
  while on the sharp star the centre must drive backwards 16.9% of the time (down to -0.194 m/s).
- Floor space (LAB_GUIDE.md table, +~0.3 m margin): sine 2.3 m forward; eight 0.7/0.5/0.6/0.6 m back/fwd/right/left;
  spiral 0.6/0.7/0.6/1.1; star 1.3 m fwd x 0.9 m right; star_full 2.5 x 1.8 m.

## 2. Wheel-speed demand vs what the robot can do (`data/explain_demands.csv`, `data/explain_wheel_speed_bins.csv`)

- Lines on the figure: 0.22 m/s = Burger speed limit used as controller clip; ~0.19 m/s = real top wheel
  speed (`sim/tune_classical.py:64`, REAL_WHEEL = 0.19, "measured on the real robot", confirmed below);
  0.17 m/s = slow-copy cap. Not drawn: 0.2277 m/s = MuJoCo wheel cap (6.9 rad/s x 0.033 m, burger.xml ctrlrange).
- Star and star_round need more than even the MuJoCo wheel cap 0.2277 m/s for 9.3% / 8.4% of the time;
  above 0.22 m/s: star 13.0%, star_round 10.3%, sine 4.5%.
- Need above 0.20 m/s: eight 22.6%, sine 30.3%, spiral 0%, star 25.9%, star_round 21.0% of the run. So much
  of the "> 0.19 m/s" time is in the 0.19-0.20 m/s band (eight 23%, sine 9%, spiral 57%, star 42%,
  star_round 47%), within the scatter of the measured plateau (0.181-0.192 m/s). The spiral only reaches 0.193.
- Measured check (odometry of all 58 logged runs in `runs/real`, Nov 23 - Dec 9, every controller): the real
  median wheel speed follows the command about 5% under it (e.g. 0.157 m/s at 0.165 commanded) up to
  ~0.19 m/s, then stays at 0.181-0.192 m/s for commands of 0.20-0.30 m/s (best lag 0.20 s). Gazebo
  (20 runs, lag 0.10 s) keeps following: median 0.265 m/s at 0.295 m/s commanded. So Gazebo never shows the
  real top speed.
- Method: wheel command = v_cmd -+ 0.08 w_cmd averaged over 0.5 s; measured = from odometry pose
  differences over the same 0.5 s window, shifted by the lag; bins of 0.01 m/s from 0.06 m/s, n >= 50 per bin.
  Lag = the shift (0-8 control ticks) with the smallest median |measured - commanded| for commands of
  0.04-0.17 m/s. Real: 4 ticks under every criterion tried. Gazebo: 2 ticks by median error, 3 by a
  proportional-fit RMSE; 3 would move the top Gazebo bin only from 0.265 to 0.269 m/s.
- Not in the figure: the slow-path sessions `runs/slower_real` (60 runs, Dec 8-9) and `runs/slow_uneven`
  (39 runs, Dec 9) level off lower, at 0.157-0.177 and 0.168-0.174 m/s for commands of 0.20-0.30 m/s (same
  method and lag). Apart from 4 runs on the eight (no slow copy), their paths need at most 0.17 m/s, so
  commands that high come mostly from the controller catching up (transients); those bins are
  selection-biased. A constant-command top-speed test would settle the exact limit (not done).
- "Measured" is wheel odometry (encoders): it is what the controller saw, not ground truth; wheel slip is invisible.

## 3. The robot (MuJoCo model `sim/tb3sim/burger.xml` + `assets/*.stl`)

- Mass 0.971 kg (chassis 0.85 + lidar 0.05 + 2 x 0.03 wheels + caster 0.01 + marker 0.001).
- Outline 138 x 178 x 191 mm (plate from 100.8 mm behind to 36.8 mm ahead of the axle; tyres 18.2 mm wide).
- Wheels: radius 33 mm, track 160 mm (+-0.08 m); rear ball caster r = 10 mm at 81 mm behind the axle.
- Tracked point: 100 mm ahead of the axle = 63 mm in front of the robot's nose.
- Centre of mass: 30.5 mm behind the axle, 92.8 mm above the floor (same as `tip_guard.py` COM_X/COM_Z).
  Static forward tip angle atan(30.5 / 92.8) = 18.2 deg (no front caster); backward over the caster 28.6 deg.
  These are model values; the real robot's CoM was not measured.
  README.md:186-188: "In MuJoCo that happens at 17.5 deg standing still (18.2 deg from its center of mass).
  ... an abrupt stop from 0.2 m/s flips it on any downhill of 12 deg or more" (README claim, not re-run here).
- Actuators: velocity servos, kv 0.1, ctrlrange +-6.9 rad/s, force +-1.4; timestep 0.005 s; IMU site at
  (-0.032, 0, 0.045) m.

## 4. Control laws as implemented (ros2_ws/src/tb3_tracking/tb3_tracking)

All controllers run at 20 Hz (CONTROL_PERIOD 0.05 s) and output (v, omega) clipped to +-0.22 m/s, +-2.0 rad/s.

- **Lab 8 point offset** (`controllers.py:15-38`, `lab8_point_offset`): p = (x + l cos th, y + l sin th);
  u = p_d' + K (p_d - p), K = diag(k1, k2) = 1 1/s; v = cos th u_x + sin th u_y;
  omega = (-sin th u_x + cos th u_y) / l; v and omega clipped independently. Reference heading and its
  rate are not used (shift_ref = False). Geometric reading (figure): u points at p_d + p_d'/k.
- **lab8_tuned** (`controllers.py:48-59`): same law with separate forward / sideways gains and the
  reference sampled `preview` s ahead. Tuned (results/tuned_classical.json, Optuna trial 35 of 60):
  k_fwd 8.57, k_side 8.38, preview 0.0011 s; score 0.110 vs 0.379 untuned.
- **Pure pursuit** (`pure_pursuit.py:70-124`): (1) centre reference from the point reference
  (th' = (-sin th xd' + cos th yd') / l, midpoint rule, 10 substeps; centre = p_d - l (cos th, sin th));
  (2) carrot = centre reference tau = 0.4 s ahead; kappa = 2 y_b / max(L_d^2, 0.05^2);
  v = clip(v_ref + k_v d, +-0.22), k_v = 4 1/s, d = how far the centre reference is ahead along the
  heading; |v| <= 2.0/|kappa| (keeps the arc when omega would saturate); omega = v kappa. v < 0 is allowed
  (bidirectional). Tuned pp (tuned_classical.json, trial 42 of 60): tau 0.317 s, k_v 12.7 1/s, L_d,min 0.020 m;
  score 0.787 vs 1.848.
- **Residual RL** (`rl_policy.py:134-142`): a = clip(MLP(obs), -1, 1); v = clip(v_base + dv a0, +-0.22),
  omega = clip(omega_base + dw a1, +-2.0). MLP 25 -> 256 -> 256 -> 2, tanh hidden, linear output.
  Observation (`rl_policy.observe`, 25 numbers): point error in the robot frame (x20, clipped +-5; 2), the
  reference at 8 look-ahead offsets 0, 2, 4, 6, 8, 12, 16, 20 steps (x5, clipped; 16), reference velocity
  forward / sideways and turn rate (3), previous command (2), base command (2). Version 2 adds IMU gravity
  x, y and measured v, omega: 29 inputs. Pure RL has no base command: 23.
  Training init (`sim/train_rl.py:67-72, 347-348`): weights N(0,1)/sqrt(fan-in), last actor layer x 0.01,
  zero biases, log_std -0.7, so a fresh policy starts as "base controller + almost nothing".
- **Terrain variants** (`lab8_imu.py`, `pure_pursuit_imu`): integral of the point error (clamped
  +-i_max), IMU feed-forward v += c_v g_fwd, omega += c_w g_left, optional tip guard (`tip_guard.py`:
  limits each change of v so the weight + braking push stays inside the wheel-caster support triangle).
  Parameters (k1, k2, ki, i_max, c_v, c_w, guard): DEFAULT (1, 1, 0, 0.05, 0, 0, 0) = class Lab 8;
  DEFAULT_IMU = the same with guard 1 (tip guard on). Without tuned gains the node uses these
  (`track.py:166`; it logs "using defaults (no IMU feedforward, tip guard on)", without the guard part for
  the non-IMU variants).
- Node details (`track.py`): reference sampled by linear interpolation at the run time; the path is
  anchored at the tracked point of the start pose; once the reference has ended, the run stops when the
  point is within 5 cm of the goal ("goal reached") or 3 s later at most ("settle time over").

## 5. Simulation cross-checks (`simulate()` and `mujoco_check()` in fig_explain.py; tables `data/explain_pp_star_sim.csv`, `data/explain_facts.csv`)

- Ideal unicycle (NumPy): wheel speeds clipped to +-6.9 rad/s, midpoint heading integration, dt 0.05 s, no
  delay; the controllers are the node's own functions. Reproduces results/difficulty.md "ideal" exactly:
  Lab 8 eight 0.09, sine 0.15, spiral 0.03, full star 0.33 cm; pure pursuit 0.13, 0.56, 0.20, 4.79 cm.
- Half star (figure): Lab 8 RMS 0.43 cm (max 1.27); pure pursuit RMS 5.35 cm (max 11.45 cm at
  t = 28.55 s, on the straight leg about 2 s after the star corner at 24.0-26.4 s). star_round: Lab 8 0.32,
  pure pursuit 1.11 cm (max 2.50): rounding the corners removes most of pure pursuit's problem.
- MuJoCo (the repo's `MjxBurger` via `tb3sim.runners.run`, one env per path on CPU; on the figure as a note):
  half star Lab 8 0.73 cm (max 1.90), pure pursuit 5.33 cm (max 11.21); star_round Lab 8 0.51 (max 1.31),
  pure pursuit 1.18 cm (max 2.68). Same numbers with the sim code as of f999ec6 (Dec 7; checked once,
  outside the script). The gap holds in the physics model; Lab 8's own error grows there.
- **LAB_GUIDE.md:266-267** lists "Half-size star / star_round, MuJoCo RMS cm: Lab 8 0.43 / 0.51, pure pursuit
  5.35 / 1.18". The star_round pair is MuJoCo, but the half-star pair (0.43 / 5.35) equals the ideal-unicycle
  result; MuJoCo gives 0.73 / 5.33. Do not quote 0.43 cm as a MuJoCo number.
- Pure pursuit's lookahead is short: median L_d 6.2-7.7 cm over the five paths (p90 16.9 cm on the star,
  when the robot lags), about half the robot's 138 mm length.

## 6. What the first residual policy actually did (Nov 24 policy, `data/explain_residual_*.csv`)

- Policy file: `policies/rl_lab8.npz` as committed in 6c32ea0 (dv 0.05 m/s, dw 0.5 rad/s; best-validation
  checkpoint at 18.0 M of 20.0 M training steps; validation RMS 0.110 cm in sim). It stayed the repo's
  rl_lab8.npz until the merge 338e6a2 (Dec 9 12:34). Re-running it on the logged inputs reproduces the
  logged commands: real sine run to 1.7e-4 m/s / 2.6e-3 rad/s; Gazebo eight to 2.3e-4 / 2.7e-3
  (reference rebuilt from the file and start pose to 1.4e-5 m).
- Real robot, sine, Nov 24 (figure): final v at a band edge 92% of steps (56% of steps at the 0.22 m/s
  cap; Lab 8's own command is at the cap on only 22%), omega 58%. The network's raw output is beyond +-1 on
  92% (v) / 58% (omega) of steps, median |a_v| 4.8: it is saturated, not nudging, and asks for more speed
  (a_v >= +1) on 86% of steps. RMS 5.08 cm and 8.56 cm for the two rl_lab8 runs that day vs 2.25 cm for
  Lab 8 alone (sine_lab8_20261124-141426; one run).
- Spiral, Dec 6 (`spiral_rl_lab8_20261206-143149`): the v1 policy re-run matches this log to 1.4e-4 m/s /
  1.7e-3 rad/s, so v1 was still in use. Omega at an edge 87%, RMS 10.75 cm vs 0.80 and 1.24 cm for the two
  Lab 8 spiral runs that day.
- Gazebo, eight (Nov 24): omega at an edge 64%, v 42%; mean |change of omega| per step 0.281 rad/s vs
  0.013 for Lab 8; RMS 0.56 cm vs 0.49 cm for Lab 8. The command zig-zags between the band edges.
- Gazebo log artefact: time stamps advance in 0.1 s steps with two control ticks per stamp and the same
  pose in both rows (50% of steps); memoryless controllers give identical pairs, the RL policy (which sees
  its previous command) does not. Real logs are evenly spaced at 0.05 s.

## 7. Policy files (from the .npz metadata and the training logs)

"checkpoint" = the npz `steps` field = the step of the best-validation checkpoint that was saved;
"of" = the last step in the training log (`results/*_training_log.csv`; v1 logs via `git show 6c32ea0:`).

| file | base | dv (m/s) | dw (rad/s) | checkpoint / training length | inputs | note |
|---|---|---|---|---|---|---|
| rl_lab8 @6c32ea0 (Nov 24, "v1") | Lab 8 | 0.05 | 0.5 | 18.0 M of 20.0 M | 25 | the repo's rl_lab8.npz until Dec 9 12:34 |
| rl_pp @6c32ea0 (v1) | pp | 0.05 | 0.5 | 19.7 M of 20.0 M | 25 | |
| rl_lab8.npz (current, Dec 9 retrain) | Lab 8 | 0.05 | 0.5 | 47.5 M of 49.9 M | 25 | new dataset |
| rl_pp.npz (current, Dec 9 retrain) | pp | 0.05 | 0.5 | 49.9 M of 49.9 M | 25 | new dataset |
| rl_lab8_op / rl_pp_op (= v3, Dec 6) | Lab 8 / pp | 0.037 / 0.055 | 0.467 / 0.575 | 19.7 / 16.4 M (length not logged) | 25 | Optuna-tuned dv, dw, smoothness weight (0.0095 / 0.0042) and learning rate; fresh pose |
| rl_lab8_smo / rl_pp_smo (= v4, Dec 6) | Lab 8 / pp | 0.029 / 0.047 | 0.084 / 0.579 | 13.1 / 3.3 M (length not logged) | 25 | trained on late pose data (`--late`: 0-100 ms old, sometimes not updated); smoothness weight 0.0396 / 0.0079; checkpoint picked on fresh + late error + 20 x turn jitter |
| rl_lab8_v5 / rl_pp_v5 (Dec 9) | Lab 8 / pp | 0.05 | 0.5 | 44.2 / 42.6 M of 49.9 M | 29 | terrain + randomisation, PI motor model |
| rl_pure | none | - | - | 42.6 M of 49.9 M | 23 | outputs v, omega directly |

- op / smo were added as rl_*_v3 / rl_*_v4 in 55e8085 (Dec 6 13:59) and renamed unchanged (git R100) in
  338e6a2 (Dec 9). Their Optuna searches used 8e6 training steps per trial (results/optuna_*.md); the length
  of the final training runs is not in results/.

## Caveats and surprises (keep on the slides where relevant)

- The 0.19 m/s real top speed is a measured property of the logged runs (median plateau 0.181-0.192 m/s in
  runs/real), not a spec; the slow sessions level off lower (selection-biased, section 2). The early rosbags
  (runs/real_*) report /odom twist up to 0.26-0.29 m/s (p99 0.22-0.26), but the speed from the /odom pose over
  0.5 s, as the figure uses, peaks at 0.20-0.21 m/s (p99 0.18-0.20): the twist field is noisier, and the
  pose agrees with the plateau.
- Every normal-speed path needs a wheel above 0.19 m/s for 40-68% of its duration, so on these paths part of
  the real-robot error can come from the speed limit rather than the controller; the slow copies (need
  <= 0.17 m/s) remove that cause. Much of that time is only 0.19-0.20 m/s: the spiral peaks at 0.193 m/s
  (0.003 above the limit) and spends all of its 57% in that band.
- The Lab 8 sketch and the pure-pursuit sketch are illustrations (error / lookahead exaggerated); the star
  panel is a simulation (ideal unicycle, MuJoCo check as a note). The trajectory and demand figures are
  computed from the trajectory files, the residual and wheel-limit figures from logged runs, the robot figure
  from the MuJoCo model.
- The residual figure covers the first (Nov 24) policy only, on single runs (2 rl_lab8 + 1 Lab 8 run on the
  sine that day); later policies may behave differently.
- `policies/tuned_gains.json` (gains for the *_terrain controllers) is not in the repo and was never
  committed; without it the node falls back to the defaults (class Lab 8 / plain pure pursuit, no integral,
  no IMU feed-forward; the `_imu` variants keep the tip guard on). runs/slow_uneven contains
  only flat-ground controllers (lab8, lab8_tuned, pp, pp_tuned, rl_lab8(_op/_smo), rl_pp(_op/_smo)).
- Training length: the `steps` stored in each .npz is the best-validation checkpoint, not the training
  length. rl_pure says 42.6 M, but its training log (Nov 23) runs to 49.9 M steps (section 7).
- LAB_GUIDE.md's half-star "MuJoCo" numbers are ideal-unicycle numbers (section 5).
