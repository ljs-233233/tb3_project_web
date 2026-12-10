# History, scope and rigor (prefix `history_`)

Everything below was read from the repo (git history of `origin/terrain` up to its showcase head
346746b, run logs, results files, policy files) or computed by `presentation/figures/fig_history.py`.
"Inferred" marks anything that is a reading of the evidence rather than a stated fact.

## Files

- Script: `presentation/figures/fig_history.py` (all figures + tables; about 11 s).
  `--run-tests` also re-runs the repo's 4 test scripts first (about 65 s on CPU; OpenCV for
  `test_artag.py` is taken from `$HISTORY_CV2_PATH`, because this machine's Python has no cv2).
- Figures (`presentation/out/`): `history_timeline`, `history_runs_by_session`, `history_scope`,
  `history_growth`, `history_data_scope`, `history_tests`, `history_validation` (+ `history_manifest.json`).
- Tables (`presentation/data/`): `history_commits.csv` (31 commits, no emails), `history_runs.csv`
  (181 real + 20 Gazebo run logs), `history_sessions.csv`, `history_loc.csv`, `history_growth.csv`,
  `history_blame.csv`, `history_policies.csv` (12 policy files ever committed), `history_rosbags.csv`,
  `history_optuna_studies.csv`, `history_tests_raw.txt` (verbatim test output) and `history_tests.csv`,
  `history_validation.csv`, `history_timeline_events.csv`, `history_facts.csv`.

## Definitions used here

- **Error** = RMS distance of the tracked point 0.10 m ahead of the robot from the reference
  x(t), y(t), from the odometry pose, over t <= reference duration (`S.load_run`). Recomputed for
  all 201 run logs (161 real, 20 real logged then deleted, 20 Gazebo); it matches each log's own
  `offset_point_rms_err_cm` to within 1e-3 cm (assert).
- **Session** = one day of real-robot runs, split by what was driven (as in `real_iterations`):
  full-speed paths on the flat floor, slow paths (no wheel above 0.17 m/s) on the flat floor,
  slow paths on the uneven floor.
- **Configuration** = policy or gain set (family + variant; `_v3` == `_op`, `_v4` == `_smo`,
  byte-identical files) x path shape x speed/floor (full speed, slow flat, slow uneven). Path shape,
  not the logged name: `figure8_004` / `random_004` count as `eight` / full-size star, and the
  full-size star (Dec 6) is kept apart from the half-size `star` (Dec 7 on).
- **Code lines** = non-blank lines (comments and docstrings included) of the 43 code files at
  346746b; run logs, results, policies, generated files and the copied class Lab 8 planner
  (`sim/tb3sim/lab8_ref`, 380 lines) are not counted.
- **Showcase head** = 346746b (Dec 9 20:27). The later commit eb7e967 (presentation work) is excluded.

## Original goals (first commit, Nov 19)

- README of 5f43630 (Nov 19 14:59): "Compares the Lab 8 point-offset controller (EECS C106A) with
  learned controllers on a TurtleBot3 Burger, in simulation and on the real robot."
  - Layout at that point: MuJoCo/MJX Burger model, batched rollouts, reference trajectories
    ("exact Lab 8 cone paths + figure-8, random, tight, limits"), the Lab 8 controller in JAX,
    the class Lab 8 planner copied unchanged, a Lab 8 gain sweep + held-out benchmark;
    `ros2_ws/src/`: "ROS 2 nodes for Gazebo and the real robot (to come)".
- First Lab 8 baseline (f0a2610, Nov 19 17:15): references capped at the wheel limit;
  the commit message assumed "the Dynamixels top out near 0.23 m/s" and noted Gazebo has no wheel limit.
- First lab guide (3f2d25d, Nov 23): "Lab 8 vs pure RL on the real TurtleBot".
- **MPC**: the only mention in the whole history is SYSTEM_SUMMARY.md line 5, "MPC was dropped"
  (added Dec 5, ab62965). No MPC code was ever committed. Inferred: MPC was in the original plan
  (proposal, not in the repo) and was cut.

## How the scope grew (dates = commit times, PST)

- Nov 19: MJX Burger + Lab 8 benchmark (5f43630); ROS 2 tracking node + 30 shared trajectories
  (2c2af7f); wheel-limit cap (f0a2610); lab-PC/laptop requirements split (cdf14db). First real runs
  that evening (4 Lab 8 runs, 18:18-18:54; a 41-min rosbag 18:14).
- Nov 22: shared set cut to 2 paths (figure8_004 -> `eight`, random_004 -> `star`, "regenerated
  bit-for-bit", 1f13831), then `sine` and `spiral` added (3cbfc29) = the 4 test paths.
- Nov 23: pure RL (PPO on MJX) + first lab guide (3f2d25d); GIF generation and README by dz3849
  (2030342, 751b8cf). Real: 10 pure-RL runs.
- Nov 24: pure pursuit + RLPP-style residual RL on Lab 8 and on pure pursuit (6c32ea0); Gazebo runs
  of all five controllers, 20 logs (9198585). Real: 5 runs. README next steps: run all five on the
  robot; domain randomization (command delay, motor response).
- Nov 25 - Dec 4: no commits on any branch.
- Dec 5 03:16: branch `UevenTerrain` (ab62965, Dylan Zu): 15-deg uneven terrain in MuJoCo, IMU
  terrain controllers, tip guard, AR-tag localisation + fusion, test_artag.py; written on top of
  the pure-RL commit plus the `real-time-tracking` content.
- Dec 6: late-pose training (v4 = `_smo`), the 2,000-path x(t), y(t) training set (10 families x 200),
  Optuna for residual RL (4 studies x 16 trials x 8 M steps) (55e8085); policy names as node
  arguments (4040928); star halved to 1.4 x 0.9 m "to fit the lab floor" (bdfc633), `star_round` (00d5928).
  Real: 17 runs, including 2 Lab 8 runs on the full-size star that ended "settle time over"
  at 66.6 and 66.0 cm.
- Dec 7: lab guide for the half-size star / v4 policies (f999ec6). Real: 25 runs. All real logs so
  far (Nov 19 - Dec 7) were committed in one batch that afternoon (f552763).
- Dec 8: slow paths (no wheel above 0.17 m/s), Optuna-tuned Lab 8 / pure pursuit (2 x 60 trials),
  tuned controllers in the node (1511975). Real: 49 runs on the flat floor; then 20 Lab 8 sine_slow
  runs logged in `runs/slower_real_uneven` (15:40-16:33).
- Dec 9: merge of `UevenTerrain` + renamed policies (`_v3` -> `_op`, `_v4` -> `_smo`; `rl_lab8`/`rl_pp`
  replaced by a hand-set 50 M-step retrain) (338e6a2, 12:34); classical-vs-RL table rebuilt (47dc762);
  terrain-trained v5 policies (6883d7d, 3a6df86); IMU subscribed with sensor-data QoS + `imu_msgs`
  logged (3b2fd8e, 16:09; the node had subscribed to `/imu` since the terrain branch, but a
  reliable subscriber gets nothing from a best-effort publisher). Real: 11 slow flat runs, then 40
  runs on the uneven course (17:23-20:23). Evening data commits: cea76c5 (adds the Dec 8 uneven
  batch), 8e3f3eb (deletes it, adds `runs/slow_uneven`), 346746b.
- Timeline labels (history_timeline): "IMU QoS fix" = 3b2fd8e; "Classical vs RL rebuilt" = 47dc762
  (the table itself was first written on Dec 8 in 1511975, with the Optuna classical gains).
- Code size (non-blank lines, first-parent line): 565 (Nov 19 first commit) -> 2,576 (Nov 24) ->
  4,124 (Dec 8) -> 6,361 at the merge (+2,237 net) -> 6,381 at the head. Docs 22 -> 783 lines.
  The +2,237 is the merge commit's net change on the main line: mostly the terrain branch's new
  files (terrain.py, tip guard, AR tags, benchmark_terrain.py, tune_gains.py, test_artag.py), plus
  the integration edits made in the merge (renames, retrain plumbing). The branch alone had 4,759
  lines on Dec 5 (it shares the Nov 19-24 code with the main line).

## Difficulties (with the evidence)

- **Pure RL did not transfer.** MuJoCo: pure RL 0.04 cm on `eight` vs Lab 8 0.22; Gazebo: 1.76 vs
  0.51 (`results/rl_pure_gazebo.md`). Real `eight`: 9 pure-RL runs 5.45-17.58 cm (median 8.56, Nov 23)
  vs Lab 8 1.88 / 2.28 / 2.90 cm on the same path (Nov 19). Led to residual RL on top of a classical
  controller (Nov 24). (Figures: `real_pure_rl`, `real_gap_ladder`.)
- **Wheel speed.** Nov 19 the cap assumed 0.23 m/s; the real wheels top out near 0.19 m/s
  (LAB_GUIDE, measured from odometry), while the normal paths need up to 0.25 m/s at a wheel
  (spiral 0.19, eight 0.21, sine 0.22, star 0.25). Fix: slow paths capped at 0.17 m/s (Dec 8, 1511975).
  Gazebo has no wheel cap, so it is kinder than the robot (f0a2610, LAB_GUIDE).
- **Floor space.** The original star is 2.7 x 1.8 m (74.7 s); both full-star Lab 8 runs (Dec 6)
  ended "settle time over" at 66.6 / 66.0 cm; the star was halved the same evening (bdfc633).
- **Late pose over WiFi.** Policies trained on fresh poses zigzag on late data: Gazebo turn-command
  jitter v3 RLPP 0.336 vs v4 (late data) 0.029 rad/s per step; RL + Lab 8 old 0.284 vs v4 0.014
  (`results/gazebo_v4.md`). Led to the late-pose `_smo` policies (Dec 6).
- **High tuned gains.** `lab8_tuned` gains are 8.57 / 8.38 vs 1 / 1; on the full-speed star they make
  it worse in the real-like simulator (15.8 vs 8.5 cm); LAB_GUIDE warns to watch for shaking and
  restricts tuned controllers to the slow paths.
- **Run-to-run spread and few repeats.** LAB_GUIDE (Dec 8): "single runs on the real robot differed
  by 1-2 cm", so run each controller 3 times (two planned loops: 48 runs, then 72 runs for the
  tuned comparison). Actual: of 42 slow-path flat configurations only 1 has >= 3 runs and 31 have
  a single run; over all real runs, 85 of 114 configurations were run once, 9 three times or more
  (`history_facts.csv`; configuration as defined above). The deleted Dec 8 uneven batch (20 runs of
  one controller on one path) spans 1.21-38.76 cm.
- **Lab PC limits.** RL extras need about 8 GB, "too big for lab quota" (README); requirements were
  split on day 1 (cdf14db): training on the laptop GPU, only NumPy policies on the lab PC.
- **Two implementations must match.** The simulator controllers are JAX (batched); the ROS node is
  NumPy. Four parity/accuracy test scripts keep them identical (see Rigor).
- **Tipping and traction on slopes (simulation).** The Burger has two wheels + a rear caster and no
  front support; static tip angle 18.2 deg (test output); "an abrupt stop from 0.2 m/s flips it on
  any downhill of 12 deg or more" (SYSTEM_SUMMARY) -> tip guard; turning while climbing a 13-15 deg
  slope slips: in MuJoCo at w = 1 rad/s the robot covers 0.11 m/s instead of 0.16 m/s on flat (SYSTEM_SUMMARY).
- **Course logistics.** course2 = 100 tiles, about 172 L solid, needs a 2.5 m square; the example
  tag map was laid out for the old 1.5 m course (SYSTEM_SUMMARY concern 8).
- **No ground truth on the robot.** Every real error is measured against odometry; no real run used
  the AR-tag pose (0 of 161 logs; older logs do not record a pose source).
- **Parallel branches and renamed policies.** `real-time-tracking` was merged into `UevenTerrain`
  by content, recorded with `git merge -s ours` (e3da5a4); on Dec 9 `rl_lab8.npz` / `rl_pp.npz` were
  replaced by a different policy under the same name, so a log named `rl_lab8` means v1 before
  Dec 9 12:34 and the retrain after (handled by timestamp in `style.controller_meta`).

## Improvements / extensions

Stated in the repo:
- README (Nov 24): domain randomization of command delay and motor response for the residual policies.
- SYSTEM_SUMMARY open concerns (Dec 5, still listed at the head): measure the real tip angle and
  centre of mass (tilt board, LAB_GUIDE step 6); hardware fix (ballast, front skid); reverse or
  diagonal descents; check the guard's braking against the real XL430 ramp; a traction limiter on w;
  front-overhang clearance (sim 0.025 m vs real plate 0.037 m); hollow printing of the 172 L course;
  a stop-on-downhill benchmark case for the tip guard; full tuning/training runs
  (`tune_gains.py --trials 1024`, six terrain policies incl. no-IMU ablations); pure RL on 15 deg
  terrain is not robust; nothing tried outside MuJoCo for terrain, AR tags on synthetic images only.
  Caveat: concern 12 ("nothing ran on the robot") was written on Dec 5 and is stale for the
  flat-floor controllers, which drove the real uneven course on Dec 9 (40 runs); it still holds
  for the four terrain controllers, the v5 policies and the AR-tag pose (0 real runs each).
- LAB_GUIDE: 3 repeats per controller and path on the slow paths; AR tags optional.
Inferred from the data (not written in the repo):
- Repeat the slow-path comparison 3+ times per configuration (31 of 42 are single runs now).
- Run the four terrain controllers (two with IMU feed-forward), the v5 terrain-trained policies and
  AR-tag fusion on the robot: none of them has a real run (`history_validation`).
- An external ground truth (AR tags or overhead camera) to measure error without odometry drift.
- Check the uneven-floor results against the deleted Dec 8 batch, or record why it was dropped.
- Publish the terrain gains: `policies/tuned_gains.json` does not exist at the head, and without it
  the four terrain controllers "warn and use the defaults (no IMU feed-forward)" (LAB_GUIDE).

## Team (from git; emails not kept)

- 31 commits, Nov 19 - Dec 9, from 3 git identities: Xueheng Zhou (21), Dylan Zu (8), dz3849 (2).
  dz3849 = Dylan Zu is inferred (same initials and "3849" in both identities; LAB_GUIDE calls the
  terrain branch "Dylan's"); not verified on GitHub. The team may include people with no commits.
- Xueheng Zhou: simulator and Lab 8 benchmark, ROS node, trajectories, pure RL, pure pursuit +
  residual RL, Gazebo runs, dataset, Optuna (RL and classical), slow paths, the Dec 9 merge,
  v5 policies, IMU QoS fix, README / LAB_GUIDE.
- Dylan Zu (incl. dz3849): GIF generation, README update, the uneven-terrain branch (terrain sim,
  IMU controllers, tip guard, AR tags, SYSTEM_SUMMARY), policy-name node arguments, and committed
  every real-robot log and rosbag in the repo (f552763, 3add3bf, cea76c5, 8e3f3eb, 346746b).
  Who drove the robot in each session is not recorded; committing a log is not the same as running it.
- Surviving non-blank lines at the head by `git blame` (rough proxy): code 3,782 Xueheng Zhou /
  2,599 Dylan Zu; docs 427 / 356. Lines added in commits are misleading here because the merge
  commit counts the branch's content under the merger's name.
- 23 of 31 commits carry a "Co-Authored-By: Claude" trailer (all 21 by Xueheng Zhou, 2 of 10 by
  Dylan Zu). Report neutrally if at all.

## Rigor: the repo's own tests (run here, Dec 10, CPU, all exit 0 and print PASS; same numbers on 3 runs; re-run independently by the reviewer: byte-identical output)

- `test_controller_parity.py` (added Nov 19; 6.6 s): Lab 8 JAX vs NumPy over 2,000 random cases
  0.00e+00; Lab 8 + IMU 8.10e-15; its defaults vs class Lab 8 0; IMU gravity node vs sim 0;
  pure pursuit + IMU 0; its defaults vs pure pursuit 0; tip guard 2.65e-14 (tolerance 1e-9);
  static tip angle 18.2 deg; 15-deg downhill stop limited to -0.27 m/s^2.
- `test_rl_parity.py` (added Nov 23; 29 s): policy NumPy vs JAX (pure, residual) 2.00e-15;
  terrain observation 1.22e-15; residual-on-PP node class vs sim 4.44e-16; pure pursuit 1.67e-16
  (tolerance 1e-9); look-ahead table 7.84e-14 and centre path 4.76e-07 (tolerance 1e-4; max over
  the reference columns, so mixed units: x, y in m, velocities in m/s, heading in rad).
- `test_node_offline.py` (added Nov 24; 26 s): the whole ROS node, offline, vs the simulator on the
  4 test paths for 17 controllers: max |RMS difference| 6.4e-05 cm for the 13 flat controllers,
  4.9e-03 cm for the 4 terrain controllers (tolerance 0.01 cm). Run with the print format widened
  from 6.3f to .7f (in memory; logic and tolerance unchanged) to read the differences.
- `test_artag.py` (added Dec 5; 3 s): part 1 = **synthetic** images (rendered tags + pixel noise,
  sigma 3 grey levels), 60 random poses per camera; error stats are over the poses where tags were
  seen. Lab camera 640x480: tags seen in 55/60, median 2.31 cm (limit 3), 95th pct 6.88 (limit 10),
  yaw 95th 2.09 deg (limit 4). Top camera 1280x720: 54/60, median 1.19 (limit 1.5), 95th 8.77,
  yaw 2.88 deg. Part 2 = fusion, with **no images**: simulated odometry (3 % scale error, 0.0001 rad
  per 20 ms = 0.3 deg/s yaw drift) and simulated tag fixes (truth + 3 cm / 2 deg noise, 10 Hz,
  30 % dropouts, 120 ms late, 5 % wild outliers shifted 60 cm in both x and y) for 60 s.
  Fused RMS 1.58 cm (limit 2), max 3.73 (limit 5); the simulated odometry alone ends 117.6 cm off
  (this is the test's drift model,
  not a measurement of the real robot's odometry). 395 fixes used, 27 rejected, 27 outliers
  injected (the test requires rejected >= injected; it does not check that the rejected fixes are
  exactly the outliers, so do not say "all outliers rejected").
- What the tests do not show: tracking quality on the robot. They show that the robot code and
  the simulator code compute the same thing, so sim-vs-real differences come from the robot, not bugs.

## Data scope (numbers in `history_data_scope`)

- 161 real-robot run logs on 7 days (Nov 19, 23, 24, Dec 6, 7, 8, 9) + 20 logged and later deleted;
  110 min of driving (sum of run durations; deleted batch 9.4 min more); 133 of 161 reached the goal.
- 40 uneven-course runs (Dec 9), all with IMU messages logged (39 in `runs/slow_uneven` + 1 in
  `runs/real`, `star_slow_lab8_20261209-202305`, max pitch 7.9 deg).
- 20 Gazebo runs (5 controllers x 4 paths, Nov 24); Gazebo v3/v4 sessions exist only as tables.
- 5 rosbags, 49.8 min (Nov 19 and Nov 23).
- 12 policy files ever committed on any branch (the terrain branch's rl_lab8/rl_pp are the same
  blobs as v1), 9 at the head. Training length: v1 ~20 M steps (log ends 19,988,480), Dec 9
  retrain ~50 M (log ends 49,938,432); the `steps` stored in a policy file is where its best
  checkpoint was taken (v1 18.0 M / 19.7 M, retrain 47.5 M / 49.9 M for rl_lab8 / rl_pp), not the
  run length (`train_rl.py` line 375; `history_policies.csv`).
- 184 Optuna trials (64 RL x 8 M steps = 512 M steps; 120 classical); 2,000 training paths
  (10 families x 200, seed 2000) + 10 reference trajectory files in `trajectories/` = 5 shapes
  (eight, sine, spiral, star, round star), the star also at full size, and 4 slow versions.
- Validation coverage (history_validation): the real-like simulator (0.19 m/s wheels, 0.18 s lag)
  results at the head cover lab8, pp, both tuned, and the _op / _smo / Dec 9 rl_lab8 + rl_pp. The
  first version of `results/classical_vs_rl.md` (1511975, Dec 8) also had pure RL (1.205 cm on the
  50 held-out paths), v1 rl_lab8 (1.184), v2 rl_lab8 (1.509) and v1 rl_pp (1.622); the Dec 9
  rebuild dropped them. The figure counts both versions ("result in the repo or its git history").
- Code 6,381 non-blank lines in 43 files; docs 783 lines in 3 files.

## Surprises worth knowing

- 20 real runs were committed and deleted within an hour (cea76c5 18:47 -> 8e3f3eb 19:53, Dec 9).
  No reason is written; LAB_GUIDE says "a bad run can be deleted". Other domains show them hollow.
- `runs/ros` (Nov 19, 4 Lab 8 runs) is the real robot, not Gazebo (inferred, checked by the
  reviewer: its control steps show wall-clock jitter, step std 5e-5 to 1.1e-4 s, like the real
  runs, while the Gazebo logs step in sim time, std 0.05 s with about half the steps repeating a
  pose; the rosbag `real_lab8_figure8` starts 18:14 and lasts 41 min, covering the 18:18-18:54 runs).
- All Nov 19 - Dec 7 real logs reached the repo in one commit on Dec 7.
- The `star` in the Dec 6 logs is the full-size star; from Dec 7 it is the half-size one.
- The 3 Lab 8 sine_slow flat runs of Dec 8 15:35-15:37 were committed with the uneven batch
  (floor uncertain; other domains bracket them). history_runs_by_session counts them in the Dec 8
  slow flat bar (45), by folder.
- The node test gives the terrain controllers (integral action) a larger node-vs-sim gap than the
  flat ones: up to 4.9e-3 cm (lab8_imu_terrain, star) vs 6.4e-5 cm (rl_pp, star); both are under the
  0.01 cm limit.
- No v5 (terrain-trained) policy, none of the four terrain controllers (`lab8_int_terrain`,
  `lab8_imu_terrain`, `pp_terrain`, `pp_imu_terrain`) and no AR-tag pose was ever used on the robot.
  The Dec 9 uneven-course runs used the flat-floor controllers (Lab 8, pure pursuit, tuned, RL).
