# Simulation benchmarks + RL training (figures `sim_*`)

- Regenerate: `python3 presentation/figures/fig_sim.py` (about 20-25 s on 4 CPU cores, no GPU). One figure:
  `python3 presentation/figures/fig_sim.py <name>` (names in `FIGURES`). The run is deterministic: two full runs
  give byte-identical PNGs and CSVs (md5 checked).
- Derived tables: `presentation/data/sim_*.csv`. Manifest: `presentation/out/sim_manifest.json`.
- Every plotted value and every result quoted in a label is parsed from results/*.md, results/*.csv, git history,
  policies/*.npz, runs/gazebo/*, or computed here with the repo's own simulator code (marked "computed here").
  Fixed settings quoted in the figure notes (limits, delays, lags, noise levels, path counts, v1 bounds) are
  typed text; each was checked against the code or md file it comes from.

## Figures (slot, content, source)

- `sim_training.png` (full 1664x720): PPO learning curves for pure RL, RL + Lab 8 (v1, Dec 9, v5) and
  RL + pure pursuit (v1, Dec 9, v5): validation RMS every 25 iterations (markers), training-batch error as a
  centred 25-iteration moving average over full windows only (light lines), ring = checkpoint kept.
  Source: results/*_training_log.csv; v1 logs from git `6c32ea0` (Nov 24). Table: data/sim_training_summary.csv.
- `sim_mujoco_bench.png` (full): RMS per test path (eight, full star, sine, spiral) and mean, 5 controllers,
  MuJoCo, log axis. Source: results/controllers_compare.md (Nov 24, v1 policies).
- `sim_delay.png` (left-two-thirds 1088x720): mean RMS vs command delay 0/50/100/150 ms (ideal unicycle + delay),
  incl. Lab 8 k = 8 (the best gain tried in MuJoCo, grid k = 0.25-8; the error was still falling at k = 8).
  Source: results/controllers_compare.md, results/benchmark_lab8_summary.md.
- `sim_to_gazebo.png` (left-two-thirds): MuJoCo mean vs Gazebo mean per controller (dumbbell), Gazebo/MuJoCo
  ratio, and the highest % of steps at a v/w limit in any of the 4 Gazebo runs. Source: controllers_compare.md,
  controllers_gazebo.md, Gazebo means recomputed from runs/gazebo/*.csv (data/sim_gazebo_runs_check.csv).
- `sim_residual_check.png` (full): base vs residual RL on 100 held-out paths by kind and on the 4 test paths;
  how big the RL correction is. Source: results/residual_check.md (v1 policies, MuJoCo).
- `sim_gain_sweep.png` (left-two-thirds): Lab 8 mean RMS vs gain k on the ideal and delayed unicycles (computed
  here, k = 0.25 to 16) + MuJoCo grid (results/benchmark_lab8_summary.md). Table: data/sim_gain_sweep.csv.
- `sim_classical_vs_rl.png` (full): heat map, 10 controllers x 7 columns (50 held-out paths: MuJoCo, delay 50 ms,
  real-like; 5 shared paths: MuJoCo, real-like; 4 slow paths: MuJoCo, real-like); colour = error / best in column.
  Source: results/classical_vs_rl.md (commit 47dc762, Dec 9). The note on the figure says the held-out paths were
  used to pick the v3/v4 RL settings.
- `sim_obs_vector.png` (wide 1664x600): the observation (one cell per number: 23 / 25 / 29) and the path from
  observation to wheel command. Source: rl_policy.py `observe`, `command`, `LOOKAHEAD`; policies/*.npz shapes
  (asserted in code). Table: data/sim_policy_shapes.csv.
- `sim_dataset.png` (full): first 3 training paths of each of the 10 path families, regenerated with the training
  seed. Source: sim/tb3sim/dataset.py (computed here). Table: data/sim_dataset_stats.csv (all 200 per family).
- `sim_dataset_bare.png` (full): the same paths with no text (no headers, names, stats, scale bars or note) and a
  transparent background; top row smooth, bottom row corner families; used on the deck's training-data slide.
- `sim_dataset_panels/<group>_<n>_<family>.png`: each family of sim_dataset_bare on its own, transparent, cropped,
  at 4x (`fig_sim.py dataset_panels`).
- `sim_optuna.png` (full): Optuna histories, 4 RL studies x 16 trials and 2 classical studies x 60 trials,
  trial 0 = starting settings, best-so-far line, base controller alone as dashed lines. Source: results/optuna_*.md.
  Table: data/sim_optuna.csv.

## Definitions (same on every figure)

- Error = distance between the point 0.10 m ahead of the robot center and the reference x(t), y(t), in cm.
  Sim tables: RMS per path, then the mean over paths. Gazebo: recomputed here from the logged pose (/odom) with
  `S.load_run`, RMS over t <= reference duration.
- Limits for every controller: |v| <= 0.22 m/s, |w| <= 2.0 rad/s (rl_policy.py `V_MAX`, `W_MAX`).
- Simulators (sim/tb3sim/sim.py; tune_classical.py; results/classical_vs_rl.md header):
  - MuJoCo (MJX) Burger = the training model: 5 ms physics step (burger.xml), 10 physics steps per 50 ms control
    step (sim.py `n_sub`, `DT_CTRL = 0.05`), wheels = velocity servos (Dynamixel in velocity mode, burger.xml).
  - ideal = kinematic unicycle with the wheel speed cap.
  - delay 50/100/150 ms = ideal unicycle, commands applied 1/2/3 control steps late, 25 ms wheel lag.
  - real-like = 1 step (50 ms) delay + 0.18 s wheel lag + wheels capped at 0.19 m/s, "as measured on the real
    robot; nobody was tuned or trained on it" (classical_vs_rl.md).
  - Gazebo-like late pose (late Optuna studies, train_rl.py --late): the 20 Hz controller runs twice per 100 ms
    tick on a 50 ms old pose (optuna_late_*.md header).
- Policy versions:
  - pure RL = `rl_pure.npz`, Nov 23 (commit 3f2d25d), 50M steps.
  - v1 = Nov 24 (commit 6c32ea0): residual on Lab 8 / pure pursuit, 20M steps, dv 0.05 m/s, dw 0.5 rad/s.
    Used in controllers_compare, residual_check, controllers_gazebo.
  - v2 = hand-set dv 0.020, dw 0.150, smooth 0.1, lr 3e-4 (trial 0 "v2 setup" in results/optuna_*.md).
  - v3 = `_op` = best fresh-pose Optuna trial: RL + Lab 8 trial 11 (dv 0.037, dw 0.467, smooth 0.00948; kept
    checkpoint at 19.7M steps), RL + PP trial 9 (dv 0.0552, dw 0.575, smooth 0.00419; checkpoint 16.4M).
  - v4 = `_smo` = best late-pose Optuna trial: RL + Lab 8 trial 15 (dv 0.029, dw 0.084, smooth 0.0396;
    checkpoint 13.1M), RL + PP trial 13 (dv 0.047, dw 0.579, smooth 0.0079; checkpoint 3.3M). Settings and
    steps from the npz metadata; they match the best rows of results/optuna_*.md.
  - Dec 9 retrain = current `rl_lab8.npz` / `rl_pp.npz`: dv 0.05, dw 0.5, smooth 0, the 2000-path data, 50M steps.
  - v5 = `_v5`: trained on terrain (observation version 2 with IMU, domain randomization, PI motor model).
  - Old names: v3 = op, v4 = smo (rl_policy.py `OLD_NAMES`).
- Residual RL command: v = v_base + dv a1, w = w_base + dw a2 with a clipped to [-1, 1], then clipped to the
  limits. Pure RL: v = 0.22 a1, w = 2.0 a2 (rl_policy.py `command`).

## Verified facts: training (sim_training, sim_obs_vector, sim_dataset)

- Algorithm: PPO written in JAX, robots simulated in MuJoCo MJX. Actor = MLP 25 -> 256 tanh -> 256 tanh -> 2,
  72,962 weights; 73,986 for v5 (29 inputs); 72,450 for pure RL (23 inputs). Source: policies/*.npz W0/W1/W2 shapes.
- Defaults: 50M steps, 2048 parallel robots, 32-step unroll (65,536 steps per PPO iteration), 4 epochs,
  8 minibatches, lr 3e-4, gamma 0.98, lambda 0.95, clip 0.2, entropy 1e-3; validation every 25 iterations and the
  best-validation checkpoint is kept. Source: sim/train_rl.py argparse defaults (same envs/unroll defaults at
  3f2d25d). Pure RL was run with 4096 robots (its log has 131,072 steps per iteration = 4096 x 32).
- Reward per 50 ms step = 0.5 exp(-err / 5 cm) + 0.5 exp(-err / 1 cm) - 0.02 |cmd - prev cmd|^2
  - smooth |a - prev a|^2 (cmd divided by the limits; err from the true simulated pose). The smooth term did not
  exist for pure RL (3f2d25d) or v1 (6c32ea0) and is 0 for Dec 9 and v5; only v2-v4 settings use it. At 3f2d25d
  the command term is written on the clipped action, which for pure RL equals the normalized command.
  Episode = 200 steps (10 s), ends early if err > 0.5 m (terrain: also tipped/scraped). 1 in 4 episodes starts
  exactly at the path start; the rest mid-path with N(0, 3 cm) position and N(0, 0.25 rad) heading noise.
  Source: sim/tb3sim/rl.py (current, 6c32ea0, 3f2d25d).
- Observation (robot frame): error now (2 numbers, x20, clipped to +-5, so it saturates at 25 cm), 8 reference
  points 0 to 1 s ahead as forward and left offsets (16, x5, clipped to +-5), reference velocity (3), last
  command (2) = 23 (pure RL); + base command (2) = 25 (residual); + IMU gravity direction (2) and odometry v, w (2)
  = 29 (v5). Source: rl_policy.py `observe`; sizes asserted against W0 rows in fig_sim.py.
- Pure RL: 381 iterations x 131,072 steps (4096 robots x 32) = 49.9M steps, 743.6 s logged; best validation
  0.102 cm at 42.6M steps; 22,095 episodes ended by the 0.5 m failure rule, 22,061 of them in the first 10% of
  iterations. Source: results/rl_pure_training_log.csv.
- v1 (Nov 24): 305 iterations x 65,536 = 20.0M steps; best validation RL + Lab 8 0.110 cm (18.0M),
  RL + PP 0.954 cm (19.7M); 1,479 s / 1,515 s logged. Source: git show 6c32ea0:results/rl_{lab8,pp}_training_log.csv.
- Dec 9 retrain: 49.9M steps each; best validation RL + Lab 8 0.00995 cm (47.5M), RL + PP 0.338 cm (49.9M);
  938 s / 956 s logged. v5 (terrain): 0.0313 cm / 0.346 cm, 2,397 s / 2,365 s, 152 / 143 failure endings.
  Source: results/rl_*_training_log.csv; the npz `steps` and `val_rms_cm` fields agree.
- README at commit 3add3bf: pure RL 50M steps "on a GPU (~15 min)"; v1 20M steps "on a laptop CPU (~25 min each)".
- Training data: pure RL and v1 used rl.make_bank (random figure-8s; random waypoint routes with 15-35 cm rounded
  corners; the same with 3-8 cm corners; sines; spirals; 200 each = 1000 paths, seed 1000). Dec 9, v3, v4, v5
  use dataset.py (added Dec 6, commit 55e8085): 10 families x 200 = 2000 paths (seed 2000), each with random
  limits (top speed 0.10-0.20 m/s, turn rate 0.8-1.5 rad/s, acceleration 0.25-0.5 m/s^2). Source: sim/train_rl.py
  (also at 3f2d25d, 6c32ea0), sim/tb3sim/dataset.py.
- Family means (all 200, computed here): duration from 17.5 s (arc) to 53.0 s (curl), length from 2.4 m (arc)
  to 7.4 m (lanechange); longest single path 119.1 s (curl). Corner families (jagged, polygon, zigzag, manhattan,
  arcline) spend 12-32% of the time stopped at corners, smooth families < 1%. Source: data/sim_dataset_stats.csv.

## Verified facts: benchmarks

- MuJoCo, 4 test paths (eight, full-size star, sine, spiral; never trained on), mean RMS: Lab 8 0.30, pure pursuit
  1.43, pure RL 0.08, RL + Lab 8 0.07, RL + PP 0.55 cm; Lab 8 with k = 8 (best of k in 0.25-8 in MuJoCo) 0.11 cm.
  Source: results/controllers_compare.md.
- Ideal unicycle: the MuJoCo-trained policies are worse than plain Lab 8 (Lab 8 0.15, RL + Lab 8 0.18, pure RL
  0.25 cm). Source: controllers_compare.md robustness table.
- Delay 0/50/100/150 ms: Lab 8 0.15 / 0.50 / 0.79 / 1.10; RL + Lab 8 0.18 / 0.18 / 0.59 / 1.11; Lab 8 k = 8
  0.07 / 0.15 / 0.29 / 5.76 cm (star alone 18.63 cm at 150 ms). Source: controllers_compare.md.
- Gain sweep (computed here, same 4 paths): ideal unicycle error keeps falling up to k = 16 (0.15 cm at k = 1,
  0.064 at k = 16); best k 13.5 at 50 ms (0.119 cm), 8 at 100 ms (0.291), 5 at 150 ms (0.575; 5.76 at k = 8,
  12.4 at k = 16). Real-like (not plotted): 4.9 cm at k = 1, best 4.5 cm at k = 4, 6.3 cm at k = 8.
  Source: data/sim_gain_sweep.csv; k = 1 and k = 8 reproduce controllers_compare.md within 0.006 cm (asserted).
- MuJoCo -> Gazebo (v1 policies, 20 runs): Lab 8 0.30 -> 0.54 cm (x1.8), RL + Lab 8 0.07 -> 0.56 (x8.0),
  pure pursuit 1.43 -> 0.92 (x0.64), RL + PP 0.55 -> 0.52 (x0.95), pure RL 0.08 -> 1.82 cm (x23). Pure RL is at a
  v/w limit in up to 74% of steps in a run (the spiral; its worst run by RMS, the star, 70%), Lab 8 in at most 1%.
  Source: controllers_gazebo.md, runs/gazebo/*.csv (every run's RMS recomputed here matches its JSON within
  1e-4 cm; all 20 reached the goal).
- Residual check (v1, MuJoCo, 100 held-out paths from the old generator, seed 7000): Lab 8 0.37 -> RL + Lab 8
  0.10 cm (-72%), pure pursuit 2.35 -> RL + PP 0.82 cm (-65%); the RL version is lower on 100 of 100 paths for both.
  On the 4 test paths the smallest gain is on the star (Lab 8 0.53 -> 0.24, -55%). Source: results/residual_check.md.
- The correction stays small: average |dv| / limit <= 0.11 and |dw| / limit <= 0.20 on the shared paths; at >= 90%
  of its limit in at most 7% of steps (RL + PP, star). Source: residual_check.md.
- Tuned classical vs RL (results/classical_vs_rl.md, Dec 9), 50 held-out paths, MuJoCo: Dec 9 RL + Lab 8
  0.015 cm (best), v3 0.020, Optuna-tuned Lab 8 0.061, Lab 8 0.260, tuned pure pursuit 0.606, pure pursuit 1.480.
- Same table, real-like, 50 held-out paths: v3 RL + Lab 8 1.171, Dec 9 RL + Lab 8 1.204, tuned Lab 8 1.235,
  Lab 8 1.868 cm (top three within 6%). Tuned Lab 8 is at a v/w limit 25% of the time vs 5% for Lab 8.
- Real-like, 4 slow paths (no wheel needs > 0.17 m/s): tuned Lab 8 best (0.27 cm), then RL + Lab 8 (0.36 Dec 9,
  0.37 v3), Lab 8 0.95 cm.
- Real-like, 5 shared paths (half-size star etc.; normal paths need up to 0.25 m/s at a wheel vs the 0.19 m/s cap):
  tuned Lab 8 5.60 cm is worse than untuned Lab 8 4.74, because of the star (15.76 vs 8.47 cm); best v3 RL + Lab 8
  3.99 cm.
- Tuned gains (Optuna, 60 trials, MuJoCo + 50 ms delay + jitter score): Lab 8 k_fwd 8.57, k_side 8.38,
  preview 0.00114 (trial 35; score on all 2000 training paths 0.110 vs 0.379 untuned); pure pursuit tau 0.317,
  kv 12.7, ld_min 0.0205 (trial 42; 0.787 vs 1.848). Source: results/tuned_classical.json, optuna_classical_*.md.
- RL Optuna studies: 16 trials x 8M steps each; score = 0.5 (MuJoCo RMS + 50 ms-delay RMS) + 20 x turn-command
  jitter beyond 1.3x the base controller's; scored on 50 tuning paths (dataset.py, 5 per family, seed 8000).
  RL + Lab 8: 0.099 (v2 settings) -> 0.044 (trial 11 = v3), Lab 8 alone 0.375. RL + PP: 0.983 -> 0.431 (trial 9),
  PP alone 1.504. Source: results/optuna_lab8.md, optuna_pp.md, sim/tune_rl.py.
- Late-pose studies: RL + Lab 8 0.433 -> 0.383 (trial 15 = v4), Lab 8 alone 0.513; RL + PP 1.075 -> 0.649
  (trial 13), PP alone 1.606. The v4 settings score MuJoCo 0.395 cm (Lab 8 alone 0.260) but late pose 0.371 cm
  (Lab 8 alone 0.767). Source: results/optuna_late_*.md.
- What mattered (fANOVA, RL + Lab 8): dw 0.34, smooth 0.30, dv 0.24, lr 0.10, hidden 0.03; late study: dv 0.90.
  Worst trials: fresh RL + Lab 8 trial 2 (128 neurons, smooth 0.81) scored 2.52 mostly from the jitter penalty
  (turn jitter 0.119 vs 0.017 rad/s per step for Lab 8 alone; its RMS errors were 0.39 / 0.76 cm, so it did not
  diverge). In the late studies the worst trials had the largest smoothness weights and errors above the base
  controller's: RL + Lab 8 trial 3 2.94 (128 neurons, smooth 2.33), trial 8 1.46 (smooth 1.38); RL + PP trial 6
  1.97 (smooth 2.51). The fresh RL + Lab 8 table has no trial 12 (16 rows numbered 0-16). Source: optuna_lab8.md,
  optuna_late_lab8.md, optuna_late_pp.md.
- Gazebo, one session (results/gazebo_v4.md; run logs not in the repo, not recomputed here): RMS Lab 8 0.51,
  old RL + Lab 8 0.49, v3 0.20, v4 0.38 cm; turn jitter (mean |change of w| per 50 ms step) Lab 8 0.014,
  old RL + Lab 8 0.284, v3 0.072, v4 0.014 rad/s.

## Checks run here (all pass)

- sim/test_rl_parity.py (re-run by the reviewer, PASS): ROS-node NumPy code vs training JAX code: observation and
  network differences 2.0e-15 / 1.2e-15 / 4.4e-16, lookahead table 7.8e-14, pure pursuit 1.7e-16; pure-pursuit
  center reference 4.8e-7.
- sim/test_node_offline.py (re-run by the reviewer, PASS): the ROS node without ROS, driving the ideal unicycle,
  logs the same error as the JAX simulation (within 0.01 cm) for 17 controllers.
- Lab 8 sweep reproduces controllers_compare.md at k = 1 and k = 8 (assert, 0.006 cm); 20 Gazebo logs reproduce
  controllers_gazebo.md (assert); policy observation sizes match the network input sizes (assert).
- fig_sim.py deterministic (md5 of every PNG and CSV identical across runs).

## Caveats (also printed on the figures where they matter)

- Three benchmark generations: (a) Nov 24 = v1 policies, full-size star 2.7 x 1.8 m (controllers_compare,
  residual_check, controllers_gazebo); (b) Dec 9 = retrained policies, half-size star 1.4 x 0.9 m (commit bdfc633,
  Dec 6) + star_round (classical_vs_rl); (c) Gazebo v3/v4 session (gazebo_v4.md). Do not compare numbers across them.
- The "50 held-out paths" of classical_vs_rl.md are tune_rl.py's tuning set: no weights or classical gains were fit
  on them, but the v3/v4 RL settings were chosen by their score on them.
- md tables are rounded to 0.01 cm; ratios (pure RL x23) use the rounded values. The slow-MuJoCo heat-map column
  has best = 0.01 cm (tie), so its colours are coarse.
- Validation sets differ between training runs (v1 / pure RL: rl.make_bank 4 per family seed 5000; Dec 9 / v5:
  dataset.py 2 per family seed 9000, v5 placed on the terrain). Compare curve shapes, not levels.
- The real-like model is a delayed unicycle with three numbers said to be measured on the robot
  (classical_vs_rl.md header; the 0.19 m/s wheel cap from odometry in runs/real per trajectories.py). Not
  re-measured or validated here.
- The v3/v4 training logs are not in the repo; only the npz best-checkpoint steps are known (RL + Lab 8: 19.7M v3,
  13.1M v4; RL + PP: 16.4M v3, 3.3M v4).
  Optuna trial scores come from shorter 8M-step trainings.
- Training wall-clock times are from the logs; the machine is not recorded in the logs.

## Independent review (Dec 10): what was checked and changed

- Re-ran the script (exit 0, about 24 s; two full runs byte-identical; nothing written outside presentation/).
- Every plotted number was re-checked against its source: training logs and npz metadata, controllers_compare.md
  (25 MuJoCo values, 24 delay values), the 20 Gazebo logs (recomputed with `S.load_run`, RMS over t <= reference
  duration; means 0.5354 / 0.9239 / 1.8228 / 0.5564 / 0.5172 cm for Lab 8 / PP / pure RL / RL + Lab 8 / RL + PP),
  residual_check.md, benchmark_lab8_summary.md, all 70 heat-map cells of classical_vs_rl.md, rl_policy.py, the
  dataset stats and every Optuna row plotted. No errors in plotted values were found.
- Figure fixes: the training-batch moving average now uses full windows only (the old `min_periods=1` made fake
  dips and spikes at run ends); training labels (steps, robots, best validation) are computed from the logs and
  git instead of typed; "curves coincide" became "overlap (within 7% at every check)"; Lab 8 k = 8 is labelled
  "best gain tried in MuJoCo" (the grid stopped at k = 8 with the error still falling); the heat map defines the
  5 shared and 4 slow paths; the MuJoCo-bench note says values are 0.01 cm-rounded; the Gazebo note says the means
  were recomputed from the logs and the ratios use 2-decimal means; the observation diagram adds the +-5 clip on
  the error inputs; all text raised to >= 22 slide px, with layout changes so nothing collides.
- Not verifiable here: gazebo_v4.md (its run logs are not in the repo); the real-like model's three numbers (taken
  from the md header and trajectories.py); the hardware behind the logged wall-clock times (README says GPU for
  pure RL and a laptop CPU for v1); v3/v4 training curves (logs not in the repo).

## Surprises / talking points

- MuJoCo says RL wins clearly: v1 residual policies cut their base's mean error by 76% (Lab 8) and 62% (PP) on the
  4 test paths and win on 100 of 100 held-out paths. Gazebo says otherwise: RL + Lab 8 0.56 vs Lab 8 0.54 cm,
  and pure RL (0.08 cm in MuJoCo) is the worst controller in Gazebo (1.82 cm). The sim-to-sim gap is the main
  finding.
- Pure RL uses its full range: up to 74% of steps at a v/w limit in a Gazebo run (Lab 8 at most 1%). A residual policy
  cannot move far from its base (|dv| <= 0.05 m/s, |dw| <= 0.5 rad/s for v1), which kept it safe.
- Even on a perfect unicycle (no physics) the MuJoCo-trained policies are worse than plain Lab 8 (0.18 and 0.25 vs
  0.15 cm): they are tuned to the MuJoCo robot.
- Delay punishes high gains: Lab 8 k = 8 is the best controller up to 100 ms delay, then jumps to 5.76 cm at
  150 ms. The best gain drops from the top of the sweep (k = 16, no delay) to k = 5 at 150 ms.
- Optuna-tuned Lab 8 (k about 8.5) is the best controller on slow paths in the real-like model, but on full-speed
  paths it is worse than untuned Lab 8 (star 15.76 vs 8.47 cm): tuning on MuJoCo + 50 ms delay did not cover the
  real wheel-speed cap.
- Late-pose training (v4) is a deliberate trade: worse than plain Lab 8 in MuJoCo (0.395 vs 0.260 cm in its Optuna
  study) but much better on the late pose (0.371 vs 0.767 cm); in the Gazebo session it had the same turn jitter as
  Lab 8 (0.014 rad/s per step, gazebo_v4.md).

## Difficulties (for the slide)

- Sim-to-sim gap: MuJoCo had no control delay or late poses; Gazebo (and the robot) do. Policies about 4x better
  than Lab 8 in MuJoCo (0.07 vs 0.30 cm) were no better in Gazebo (0.56 vs 0.54 cm).
- Zigzag: accurate RL policies made jittery turn commands in Gazebo (0.284 rad/s per step vs 0.014). Addressed with
  a smoothness penalty, late-pose training, and a jitter term in the Optuna score.
- Fair comparison: the classical gains had to be tuned on the same data and score as the RL (tune_classical.py).
  Tuning cut Lab 8's held-out MuJoCo error from 0.260 to 0.061 cm (RL + Lab 8: 0.015).
- Moving targets: several policy versions, two star sizes and three benchmark generations between Nov 23 and Dec 9.
- Compute: each RL run is 20-50M simulated steps (12-40 min per run in the logs); each RL Optuna study is
  16 trainings of 8M steps.

## Improvements / extensions (if more time)

- One frozen benchmark for everything: the same paths, simulators and policy files for every controller, run in
  MuJoCo, Gazebo and on the robot, with jitter and % at limit reported next to RMS.
- Identify a robot model from real logs (delay, wheel lag, speed cap), train and tune on it with domain
  randomization, and re-tune the classical gains on the same model.
- Delay-aware base controller (predict the pose forward by the measured delay) before adding RL on top.
- Train with real-like dynamics and late poses together; slow the reference down where the wheel cap would be hit.
