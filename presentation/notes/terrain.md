# Uneven terrain, IMU and tip-over safety: verified facts

Regenerate every figure and table: `python3 presentation/figures/fig_terrain.py` (80-85 s on 4 CPUs,
byte-identical on re-run; independently re-run and checked 2026-12-10). Figures: `presentation/out/terrain_*.png`;
tables: `presentation/data/terrain_*.csv`. "Re-run here" = computed for this presentation from repo code.
"Doc claim" = read from a repo document, not re-run. Everything else is read from repo data files.

## Definitions
- Error = RMS distance of the point 0.10 m ahead of the robot from the reference, over t <= reference duration,
  from the pose the controller used (wheel odometry on the real robot, not ground truth). Recomputed from every
  CSV with `S.load_run`: all 84 plotted runs match `offset_point_rms_err_cm` in their JSON within 0.0001 cm
  (the script asserts < 0.02 cm).
- Pitch > 0 = nose down, roll > 0 = left side up (track.py:348, from the IMU gravity direction).
- Tip margin = distance (mm) from the static tipping point to the nearest edge of the wheel-caster triangle
  (tip_guard.margin, IMU only). Level ground: 30.5 mm (front edge).
- Slope = steepest gradient of the height map; curvature = largest convex curvature (Hessian), as terrain.patch_stats.

## Terrain generator (sim/tb3sim/terrain.py)
- One 5 mm grid is the single source for the printed tiles and the 2 cm simulation height field (README.md:183).
- Random smooth bumps (Gaussian-filtered noise, sigma found by bisection, terrain.py:94-97) limited to 15 deg slope
  and 2 /m convex curvature; 0.7 m smooth border; starts on flat floor. Doc claims: 15 deg was picked as close to
  the forward tip angle (terrain.py:16); the curvature limit protects the 8-10 mm ground clearance (README.md:180).
- Under the slope limit a bump's steepest slope grows with height, so "steep" patches are raised to ~90-100 mm
  until they reach 15 deg (README.md:180-182).

## course2, the printable course (courses/course2.npz, checked by re-computing)
- 2.5 m x 2.5 m, 501 x 501 points at 5 mm, 10 x 10 tiles of 250 mm, 2 mm base; seed 0, sigma 0.2096.
- Peak 95 mm above the base = 97 mm above the floor, at (1.40, 1.80) m. Max slope 15.0 deg, max convex
  curvature 1.94 /m (patch_stats re-run: identical). On the 2 cm sim grid: 14.93 deg, 1.90 /m.
- Area: 77 % is more than 2 mm above the base; 19.9 % is at least 50 mm above the base (21.3 % at least 50 mm
  above the floor). Slope >= 10 deg on 8.3 %, >= 12 deg on 3.3 %, >= 14 deg on 0.35 %; mean slope 4.46 deg,
  median 3.98 deg (data/terrain_slope_hist.csv). Solid volume 172.3 L with the tile-export formula
  (terrain.py:385-390; 172.4 L if the shared outer edge row/column is counted).
- All four recorded start poses are on flat floor just outside the 2.5 m square (LAB_GUIDE.md:314, 320-322).
  Share of the path over terrain: sine 96.9 %, star 99.0 %, spiral 53.7 %, eight 42.6 %
  (course2.npz `over_terrain`, reproduced exactly).
- Surprise: the star value only reproduces with the ORIGINAL 2.7 m star (star_full). The star was halved on Dec 6
  (commit bdfc633), a day after course2 was made (Dec 5, ab62965). The half-size star from the same start is
  98.2 % over terrain but only reaches 75 mm height (vs 97 mm).
- Course added to the main tree in merge 338e6a2 (Dec 9 12:34). course1 (6 x 6 tiles, 50 mm, 12.2 deg) also exists.

## Simulation worlds (re-run here with terrain.make_world(0) and make_test_world(course2, seed=1))
- Training world (train_rl.py:321, tune_gains.py:77): 19 x 19 m, 16 patches of 2.5 m in 4 columns:
  30 mm (7.2-8.5 deg), 50 mm (9.7-10.4 deg), 70 mm (11.4-14.1 deg), steep 90.25 mm (15.0 deg).
- Held-out benchmark world (benchmark_terrain.py:144): 27 x 13.5 m; 3 new patches each of 30 mm (7.0-7.8 deg),
  60 mm (11.4-12.6 deg), steep 90-95 mm (15.0 deg), plus course2 and a 5 m flat zone (data/terrain_worlds_patches.csv).
- Only the benchmark is held out: train_rl.py also places its validation paths on the training world
  (train_rl.py:323), so the "validation RMS" in the training logs is not a held-out score.

## Tipping physics (tip_guard.py, checked by running the module)
- The Burger stands on 2 wheels + rear caster (8.1 cm behind the axle), no front support. CoM 3.05 cm behind
  the axle, 9.28 cm up (tip_guard.py:38-40, from the MuJoCo model, not measured on the robot).
- Standing still it tips forward when tan(slope) = 0.0305 / 0.0928: 18.2 deg.
- Braking pushes the tipping point forward. Largest deceleration before it crosses the wheel contact:
  G (0.3287 cos(slope) - sin(slope)) = 3.22 m/s^2 on flat, 1.47 at 10 deg, 0.58 at 15 deg, 0 at 18.2 deg.
- The guard keeps 3 mm margin (MARGIN = 0.003, tip_guard.py:42): allows 2.91 m/s^2 on flat, 0.27 at 15 deg,
  none past 16.5 deg (then it refuses to brake, tip_guard.py:27-30). Code output == formula (asserted in fig_terrain.py).
- An abrupt stop command (0.2 m/s to 0 within one 50 ms tick) asks for 4 m/s^2: more than the 3.22 m/s^2 limit
  even on flat ground. The simulated PI motors deliver less (3.3-3.7 m/s^2 in the first tick), and on flat ground
  that is too brief to tip (MuJoCo: 1.1 deg pitch); downhill the limit falls fast, and from 11 deg (0.2 m/s) it flips.
- CoM +-5 mm along x (the domain-randomisation range, sim.py:43) moves the static tip angle to 15.4-20.9 deg. The
  guard's 3 mm margin is equivalent to a CoM 3 mm further forward, so it does not cover the full +-5 mm range.
- Doc inconsistency: tip_guard.py:18 says "~0.4 m/s^2 at 15 deg"; the model gives 0.58 (no margin) or 0.27
  (3 mm margin, the value README.md:192 quotes).

## MuJoCo stop test (re-run here; fig terrain_tip_sim, data/terrain_tip_sim*.csv)
Setup: burger.xml + sim.py base-plate spheres, PI wheel motors at nominal values (MOTOR_NOMINAL), no latency or
randomisation, uniform slope via tilted gravity, 20 Hz control; drive downhill 3 s, command v = 0, watch 2 s.
Sweep: slopes 0-17 deg in 0.5 deg steps x start speeds 0.10 / 0.15 / 0.20 m/s x {abrupt, through the guard}.
- Abrupt stop flips the robot (tilt > 35 deg) on every slope from 11.0 deg (0.20 m/s), 12.5 deg (0.15 m/s),
  14.5 deg (0.10 m/s). README.md:188 / SYSTEM_SUMMARY.md:42 / tip_guard.py:19 say ">= 12 deg" for 0.2 m/s;
  this re-run says 11 deg.
- Before flipping: max forward pitch 1.1 deg on flat, 4.7 deg at 8 deg, 9.6 deg at 10.5 deg (0.2 m/s).
- At 15 deg the abrupt stop from 0.2 m/s flips 0.35 s after the command. First-tick deceleration of the PI
  motors: 3.3-3.7 m/s^2 from 0.20 m/s, 2.4-2.9 from 0.15, 1.6-2.0 from 0.10 m/s.
- Through the guard: no flip up to 17 deg at any speed; max pitch 0.67 deg (at 15 deg from 0.2 m/s: below 0.3 deg);
  caster lift <= 0.47 mm (<= 0.01 mm at 12-15 deg; SYSTEM_SUMMARY.md:49 says <= 0.3 mm).
- At 15 deg from 0.2 m/s the speed is below 5 mm/s 0.95 s after the command (0.45 s from 0.10 m/s). After that the
  chassis creeps at about 6 mm/s while the command is 0 and the wheels are still (rim speed -0.15 mm/s): MuJoCo
  soft-contact slip. Holding v = 0 on a 15 deg slope from rest gives the same 6.2 mm/s (re-run here).
  Say "speed ~0 after 0.95 s", not "stopped".
- At 16 deg it still rolls 2 s later: 0.13 m/s from 0.2 m/s (SYSTEM_SUMMARY.md:50 says 0.12), 0.03 from 0.10 m/s.
  From 16.5 deg it does not brake and the robot speeds up to 0.21-0.23 m/s (V_MAX = 0.22), as tip_guard.py:27-30
  describes ("refuses to brake ... asks for a little acceleration").
- Slow tilt (0.1 deg/s) with the robot holding still: caster lifts at 18.0 deg. Docs say 17.5 deg in MuJoCo
  (README.md:187, tip_guard.py:16); the CoM model says 18.2 deg.
- The whole guard argument assumes the real motors follow the commanded speed ramp like the sim's PI model; the
  Dec 5 commit (ab62965, open item 5) flags the real XL430 behaviour as unchecked.

## IMU controllers and logging
- lab8_imu_terrain / pp_imu_terrain (called lab8_imu / pp_imu before the Dec 9 merge) add IMU slope feed-forward
  v += c_v g_fwd, w += c_w g_left (lab8_imu.py:58-59, pure_pursuit.py:133) and run the tip guard (README.md:188-189).
  Smoke tuning picked c_v = c_w = 0 for Lab 8 (no feed-forward) and c_w = 1.15 for pure pursuit
  (SYSTEM_SUMMARY.md:137-138).
- track.py logs g_fwd, g_left, roll_deg, pitch_deg, tip_margin_mm every tick and warns once below 5 mm
  (track.py:343). Before the first IMU message it logs the flat default g = (0, 0, -1) (pitch = roll = 0); those
  rows are excluded from all IMU statistics here (2, 1 and 2 rows in three uneven runs).

## Domain randomisation for terrain RL (sim.py:39-45)
- Motor kp 0.06-0.15, ki 0.5-2.0, stall torque 1.0-1.5 N m, no-load speed 7.0-8.2 rad/s; command latency
  0-50 ms; friction 0.6-1.2x; mass 0.85-1.2x; CoM x +-5 mm; IMU bias +-0.02 rad per axis; IMU noise 0.003.
- Episode events (sim.py:33-34, 181-199): tipped (tilt > 35 deg), scrape (base sphere < 1 mm from ground),
  caster lifted > 5 mm (diagnostic only).

## What ran in simulation
- Shortened-run (smoke) MuJoCo terrain table, SYSTEM_SUMMARY.md:100-115, written Dec 5 (ab62965): 32 tuning trials,
  15M RL steps, 2 placements. Values copied from the doc, not re-run here (MJX batched is too slow). Doc claims: no
  run tipped, scraped or lifted its caster; the course column is dominated by star (wheel slip while turning on
  13-15 deg slopes, SYSTEM_SUMMARY.md:117-122).
- Row identities: rl = flat-trained pure RL (policies/rl_pure.npz, Nov 23); flat-trained rl_lab8 / rl_pp = the
  Nov 24 policies (the table predates the Dec 9 retrain); terrain RL rows are 15M-step smoke policies, not v5.
- Name trap: the Dec 9 merge renamed the sim terrain controllers (lab8_tuned -> lab8_int_terrain, lab8_imu ->
  lab8_imu_terrain, pp_tuned -> pp_terrain, pp_imu -> pp_imu_terrain). These are terrain-tuned gains, NOT the
  flat-floor Optuna lab8_tuned / pp_tuned that ran on the real robot. lab8_int_terrain and lab8_imu_terrain share
  one row because the IMU variant has c_v = c_w = 0 and the guard never acts on the benchmark paths
  (ab62965, open item 9).
- Inconsistency: SYSTEM_SUMMARY.md:126 says rl_pp terrain+IMU "has the best course score of all controllers
  (2.77)", but the same table gives pp 2.39, pp_terrain 2.42, pp_imu_terrain 2.47. It is the best among the RL rows only.
- Full terrain-trained policies v5 (commits 6883d7d, 3a6df86, Dec 9): 762 iterations, 49.9M steps, 0.67 / 0.66 h;
  best validation RMS rl_lab8_v5 0.031 cm (at 44.2M steps), rl_pp_v5 0.346 cm (validation paths on the training
  world, see above); 152 / 143 episodes ended by a failure out of ~248k (results/rl_*_v5_training_log.csv).
  Flat-test averages (results/rl_lab8_v5_eval.md): Lab 8 0.22, pp 1.58, rl_lab8_v5 0.09, rl_pp_v5 0.68 cm.

## What ran on the real robot
- Uneven floor: runs/slow_uneven, 39 runs Dec 9 17:23-18:44, plus one star Lab 8 run filed in runs/real
  (star_slow_lab8_20261209-202305, commit 346746b "star lab8", RMS 2.46 cm; the same commit added
  runs/slow_uneven/star_lab8.gif). 10 controllers (lab8, lab8_tuned, pp, pp_tuned, rl_lab8/_op/_smo,
  rl_pp/_op/_smo) x sine/spiral/star slow paths.
- Flat floor: runs/slower_real, 44 runs of the same paths: 32 on Dec 8 13:25-15:13, 9 on Dec 9 13:50-14:10, and 3
  of unclear floor on Dec 8 15:35-15:37 (see caveats). Two Dec 8 runs with the Nov 24 rl_lab8 / rl_pp policies are dropped
  (sine rl_lab8 20261208-132950, 7.54 cm; sine rl_pp 20261208-133857, 7.65 cm).
- RL policies are the same files on both floors: rl_*_op / rl_*_smo.npz (uneven runs) are byte-identical renames of
  rl_*_v3 / v4.npz (flat runs) (git blobs 55e8085 vs 338e6a2), and rl_lab8.npz / rl_pp.npz last changed Dec 9 12:34,
  before every Dec 9 run.
- Never run on the robot: the terrain controllers (lab8_int_terrain, lab8_imu_terrain, pp_terrain,
  pp_imu_terrain), the tip guard, the v5 policies. No runs/real_terrain folder exists. policies/ holds no
  tuned_gains.json (only the .npz policies).
- Flat vs uneven (fig terrain_real_uneven, data/terrain_real_uneven.csv): uneven median above flat median in 20 of
  30 controller x path cells; median ratio 1.28 (0.06-7.6), geometric-mean ratio 1.13; sign test p = 0.10
  (two-sided; one-sided 0.049). n = 1-3 runs per cell, different sessions (flat: Dec 8 and Dec 9 afternoon;
  uneven: Dec 9 evening): weak evidence that the floor hurt tracking. Best uneven runs: sine rl_pp_smo 0.93 cm, star rl_lab8_op 0.99 cm, spiral rl_lab8_smo 1.24 cm.
  Worst: spiral rl_pp_op 74.7 cm (settle time over).
- IMU, slow sine/spiral/star runs (data/terrain_imu_runs.csv). Flat: 9 runs (1 Lab 8 + 4 rl_lab8 + 4 rl_pp, Dec 9
  13:50-14:10; the Dec 8 runs have no IMU columns). Uneven: all 40 runs. Largest pitch change, median 2.2 deg flat
  vs 6.2 deg uneven; roll change 1.5 vs 3.2 deg; smallest tip margin 29.3 vs 25.1 mm (lowest 19.4 mm, pp_tuned star).
- "Change" is measured from the median of each run's first second, which includes the start-up acceleration:
  standing pitch (first 3 IMU rows) is -2.3 deg median on the flat floor (-2.9 to -1.7), but the first-second median
  is -3.1 (-4.0 to -1.9). The standing offset may be IMU mounting or floor slope; the logs cannot separate them.
  Six uneven spiral runs start at -4.6 to -5.6 deg pitch, i.e. on a spot tilted 2-3 deg more than the flat-floor starts.
- Example (fig terrain_imu_trace): Lab 8 sine slow, flat 1.21 cm vs uneven 1.37 cm; pitch change 2.1 vs 4.0 deg,
  roll change 0.9 vs 1.9 deg; tip margin min 30.9 vs 27.4 mm. On course2 this path would reach 14.4 deg pitch,
  12.6 deg roll.

## Was the uneven floor the printed course2? Probably not (an inference, not documented either way).
- LAB_GUIDE.md:311-380 prescribes printing course2 (100 tiles, up to 97 mm), starting from the recorded poses, the
  terrain controllers, and logging to runs/real_terrain. None of that is in the repo. The only commit that mentions
  printing is the Dec 5 design commit ab62965, which lists it as an open item ("print hollow shells; needs a 2.5 m
  square plus margins"). No photos, STL exports or logs of the course are committed.
- Laying the 40 logged odometry paths on course2 from its recorded start poses predicts max pitch 14.3-14.4 deg
  (sine), 5.5-9.4 (spiral), 6.6-7.0 (star) and max roll 12.6-13.4, 9.6-11.9, 7.1-7.9 deg. Measured: roll change
  <= 4.0 deg on every run; sine pitch change 4.0-5.7 deg. Star pitch change (6.0-9.9 deg) is NOT below the
  prediction (accelerations at the star corners also move the IMU). Time correlation predicted vs measured:
  pitch -0.31 to 0.26, roll -0.44 to 0.20.
- So the uneven runs were most likely on some lower, undocumented uneven surface (or course2 placed elsewhere).
  Say "uneven floor", not "printed course".

## Caveats to state on slides
- Real errors are odometry errors. Odometry cannot see wheel slip on bumps, so true uneven-floor errors can differ
  (likely larger).
- IMU tilt is the onboard orientation estimate; robot accelerations also move it (flat floor: up to 3.8 deg pitch change).
- runs/slower_real holds 3 Lab 8 sine runs at Dec 8 15:35-15:37 (RMS 12.0 / 4.8 / 4.3 cm) committed with a since-
  deleted uneven batch (runs/slower_real_uneven: 20 Lab 8 sine runs Dec 8 15:40-16:33, RMS 1.2-38.8 cm, added
  cea76c5, deleted 8e3f3eb). Their floor is unclear: shown as hollow grey circles, left out of medians.
- Tip numbers rest on the modelled CoM; SYSTEM_SUMMARY.md:143-146 lists the real CoM as unmeasured (open concern).
- The stop test is simulated with nominal motors; the guard never ran on the robot.
- presentation/figures/style.py controller_meta maps any "*_terrain" name to Lab 8 / pure pursuit with the
  "Optuna-tuned gains" label; an "rl_lab8_terrain" name would get the wrong family, and pp_terrain would read like
  the flat pp_tuned (not used in these figures).
