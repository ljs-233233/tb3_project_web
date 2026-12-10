# Real-robot results: verified notes (domain `real`)

Regenerate everything with `python3 presentation/figures/fig_real.py` (about 15 s, deterministic: two runs in a row give byte-identical PNGs, CSVs and manifest). It writes:
- 15 PNGs to `presentation/out/real_*.png`
- tables to `presentation/data/real_*.csv`
- the manifest to `presentation/out/real_manifest.json`

Unless another source is named, every number below comes from that script. Its inputs are `runs/*/*.json|csv`, `results/*.md`, the rosbags in `runs/real_*` and git history. An independent review re-derived the numbers in this file from the run JSON/CSV files and git history; anything that could not be checked is marked **(not verifiable)** or **(inferred)**.

## Definitions (used by every figure)

- **Error.** Distance from the reference point to the tracked point, which sits 0.10 m ahead of the robot (`style.L_POINT`). The pose is the controller's own: wheel odometry.
  - All 51 runs that record `pose_source` say `odom`. The other 130 runs were logged before that option existed.
  - **RMS** is taken over t <= reference duration.
  - For all 181 runs the recomputed RMS matches the logged `offset_point_rms_err_cm` to within 1e-4 cm (the script asserts 1e-3).
- **Reached goal.** The tracked point is within `goal_tol` = 0.05 m once the reference ends. Otherwise the node stops `settle_time` = 3 s later and logs "settle time over" (`ros2_ws/src/tb3_tracking/tb3_tracking/track.py` l.121-122, 333-334).
- **Saturated %.** Logged by track.py (l.389): the share of steps with |v| >= 0.2199 m/s or |w| >= 2 - 1e-4 rad/s.
  - **v at limit % / w at limit %** apply the same test to one channel at a time, using the run CSV.
- **Jitter.** The mean |change of w_cmd| between consecutive logged steps (rad/s per step), for t <= reference end. The real robot logs at the 20 Hz control rate (50 ms per step).
  - `results/gazebo_v4.md` defines its Gazebo jitter "per 50 ms step". The Dec 6 Gazebo logs behind that table are not in the repo **(not verifiable)**. In the Nov 24 Gazebo logs that are (`runs/gazebo`), every command is logged on 2 rows per 0.1 s simulated tick, so half of the per-step changes are zero. If the Dec 6 session logged the same way, Gazebo jitter is about half of the per-tick change **(inferred)**. Compare Gazebo jitter values with each other, not with real ones.
- **Turn ratio.** The least-squares slope of the odometry turn rate on w_cmd. Both are 5-step moving averages, and the slope is taken at the 0-0.5 s lag where they correlate best. A ratio of 1 means the robot turns as commanded.
- **Frozen pose.** Logged x, y and theta stay identical for 3 or more consecutive rows, meaning the odometry did not update.
- **Transfer ratio.** Real RMS divided by the real-like simulator's RMS for the same controller on the same path, taken from `results/classical_vs_rl.md`.
- **Real-like simulator.** 1 step delay, 0.18 s wheel lag, wheels capped at 0.19 m/s (`sim/tune_classical.py` l.64-67: `REAL_WHEEL = 0.19`, "measured on the real robot"). Nothing was trained or tuned on it.
- **Slow paths** (`*_slow`). Retimed so that no wheel needs more than 0.17 m/s (`SLOW_WHEEL`, `sim/tb3sim/trajectories.py` l.66). The nominal paths need up to 0.25 m/s.

## Controllers and policy versions (how runs are labelled)

- **Lab 8**: point-offset feedback linearization, k1 = k2 = 1, l = 0.10 m.
- **Pure pursuit (PP)**: tau 0.4, kv 4, ld_min 0.05.
- **tuned**: Optuna, 60 trials, from commit 1511975 (Dec 8); see `results/optuna_classical_lab8.md` and `_pp.md`.
  - Lab 8: k_fwd 8.57, k_side 8.38, preview 0.00114.
  - PP: tau 0.317, kv 12.7, ld_min 0.0205.
  - Scored on MuJoCo plus a 50 ms delay model, not on the real-like simulator.
- **Residual RL versions**:
  - **v1**: the first `rl_lab8.npz` / `rl_pp.npz` (Nov 24).
  - **v2**: `rl_lab8_v2.npz`.
  - **v3** = `*_op` and **v4** = `*_smo`. Both were added in 55e8085 (Dec 6) and renamed at merge 338e6a2. The git blobs are identical: `rl_lab8_v3`/`_op` 362eda6, `rl_lab8_v4`/`_smo` e2f9162, `rl_pp_v3`/`_op` 27de761, `rl_pp_v4`/`_smo` 911b058.
  - v4 is the "late data" policy (`LAB_GUIDE.md` l.260: "late-data training"). With `--late`, checkpoints are scored with fresh and late pose data (late = 1 step old, updated every 2nd step) plus a penalty for turn-command jitter above 0.03 rad/s per step (`sim/train_rl.py` l.177-185).
  - **Dec 9**: a retrain with hand-set settings that replaced `rl_lab8.npz` / `rl_pp.npz` (blobs c68fba/d5d8f9 to b6349e/c380b8) at merge 338e6a2 (2026-12-09 12:34 -0800). Runs before that minute used v1; runs after it used the retrain (`style.RETRAIN_CUTOFF`).
  - `classical_vs_rl.md` was rebuilt with the Dec 9 retrain at 47dc762, so its `rl_lab8` / `rl_pp` rows mean Dec 9. It has no v1 row any more. Its Dec 8 version (1511975) gave the v1 policies real-like slow-path means of 0.40 cm (RL+Lab 8) and 0.53 cm (RL+PP).
  - **v5**: terrain-trained, from 6883d7d / 3a6df86 (Dec 9 afternoon). It is in `policies/`, but **no logged run used it**.

## Inventory

- **181 runs**: runs/gazebo 20, runs/real 58, runs/slower_real 60, runs/slow_uneven 39, runs/ros 4.
  - That gives **161 real-robot runs** (121 on the flat floor, 40 on uneven terrain) plus 20 in Gazebo.
- **runs/ros (Nov 19) is the real robot.** The rosbag `runs/real_lab8_figure8` has 4 /cmd_vel bursts that equal those 4 logs (max |diff| 5e-6).
- **Path names changed over time.** The figures group runs by physical path:
  - `figure8_004` = eight and `random_004` = full-size star. These are the Nov 19 names. Commit 1f13831 (Nov 22, "Keep two shared trajectories: eight and star") renamed them `eight.npz` and `star.npz`.
  - The logged name `star` is the full-size star (74.7 s reference) on Dec 6 and a half-size star (42.35 s) from Dec 7 on. The figures label these "full star" and "star".
- **133 of 161 real runs reached the goal**; 28 ended "settle time over". All 20 Gazebo runs reached the goal.
- **Sessions** (`data/real_iterations.csv`, n / median cm / goal):

| session | n | median cm | goal |
|---|---|---|---|
| Nov 19 | 4 | 2.59 | 4/4 |
| Nov 23 | 10 | 8.60 | 10/10 |
| Nov 24 | 5 | 5.08 | 5/5 |
| Dec 6 | 17 | 15.49 | 11/17 |
| Dec 7 | 25 | 9.84 | 18/25 |
| Dec 8 nominal | 4 | 3.86 | 4/4 |
| Dec 8 slow | 45 | 1.84 | 36/45 |
| Dec 9 flat | 11 | 2.61 | 9/11 |
| Dec 9 uneven | 40 | 2.59 | 36/40 |

## Facts per figure

**real_slow_flat**: slow paths, flat floor, Dec 8-9 (`data/real_runs.csv`, env = real_flat, speed = slow; 56 runs).
- Median cm, best first:

| controller | median cm | range cm | n | note |
|---|---|---|---|---|
| RL+Lab 8 v3 | 0.86 | 0.61-2.73 | 5 | |
| RL+PP v4 | 0.97 | 0.71-1.36 | 4 | |
| RL+Lab 8 v4 | 1.01 | 0.70-1.33 | 5 | |
| Lab 8 tuned | 1.26 | 0.94-23.38 | 5 | |
| RL+PP Dec 9 | 1.34 | 0.94-27.45 | 5 | |
| Lab 8 | 1.67 | 0.81-12.02 | 9 | 3 runs floor-uncertain |
| PP | 2.49 | 1.24-38.31 | 5 | |
| RL+Lab 8 Dec 9 | 6.31 | 2.25-14.01 | 5 | |
| RL+Lab 8 v1 | 7.54 | | 1 | |
| RL+PP v1 | 7.65 | | 1 | |
| RL+PP v3 | 8.96 | 1.84-38.06 | 4 | |
| PP tuned | 26.84 | 13.71-51.00 | 7 | 1 of 7 reached the goal |

- Real-like predictions, as the mean over the 4 slow paths (current `classical_vs_rl.md`):

| family | default | tuned | Dec 9 | v3 | v4 |
|---|---|---|---|---|---|
| Lab 8 | 0.95 | 0.27 | 0.36 | 0.37 | 0.64 |
| PP | 1.39 | 1.44 | 0.62 | 0.65 | 0.61 |

- Lab 8's flat median drops to 1.36 cm without the 3 floor-uncertain sine runs (see Caveats).

**real_slow_uneven**: 40 runs on Dec 9 (sine, spiral and star slow; no round star).
- 36 runs reached the goal. Median 2.59 cm, range 0.93-74.67.
- Medians:

| controller | median cm | range cm | n |
|---|---|---|---|
| RL+Lab 8 v4 | 1.24 | 1.17-1.84 | 3 |
| PP | 1.48 | 1.26-4.34 | 3 |
| Lab 8 | 1.95 | 1.37-2.46 | 4 |
| RL+Lab 8 v3 | 2.01 | 0.99-40.43 | 5 |
| RL+PP Dec 9 | 2.54 | 2.06-19.54 | 4 |
| RL+PP v4 | 3.09 | 0.93-7.52 | 3 |
| RL+Lab 8 Dec 9 | 3.15 | 1.03-13.37 | 3 |
| RL+PP v3 | 4.52 | 0.97-74.67 | 5 |
| Lab 8 tuned | 4.74 | 1.44-12.72 | 7 |
| PP tuned | 15.25 | 6.89-16.66 | 3 |

- The two worst runs are both v3 on the slow spiral, and neither reached the goal: RL+PP v3 at 74.67 cm and RL+Lab 8 v3 at 40.43 cm.
- **Uneven terrain did not raise every controller's median.** 6 of 10 controllers had a higher median on uneven terrain than on the flat floor; 4 had a lower one (PP 1.48 vs 2.49, RL+Lab 8 Dec 9 3.15 vs 6.31, RL+PP v3 4.52 vs 8.96, PP tuned 15.25 vs 26.84 cm). With 1-2 runs per path, a median 2.6x run-to-run spread and a different path mix (no round star on uneven terrain), these data cannot separate a floor effect from noise.

**real_gap_ladder**: nominal paths; MuJoCo (`results/controllers_compare.md`) / Gazebo (`results/controllers_gazebo.md`) / real. Both sim tables are from Nov 24, so residual RL here is v1.
- eight:
  - Lab 8: 0.22 / 0.49 / 1.55-2.90 cm (n 4: 3 on Nov 19, 1 on Dec 8).
  - Pure RL: 0.04 / 1.81 / 5.45-17.58 cm (n 9, median 8.56).
  - No pure-pursuit-family controller was run on the real eight (only Lab 8, tuned Lab 8, RL+Lab 8 v1/v2 and pure RL).
- Residual RL v1: 0.01-0.04 cm in MuJoCo, 0.22-0.60 cm in Gazebo, 2.14-27.36 cm on the real robot. The worst is RL+PP v1 on the spiral at 27.36 cm.
- Real median divided by MuJoCo: classical controllers 5-9x, learned controllers 54x or more. MuJoCo values are rounded to 0.01 cm, so the learned ratios are rough.
- That is a relative statement. In absolute real error the picture is mixed: on the sine, RL+PP v1 (2.14 cm) beat PP (5.78 cm); on the spiral it did not (27.36 vs 0.92 cm). These are single runs.

**real_pure_rl**: real eight, 9 pure-RL runs on Nov 23, against the 3 Lab 8 eights of Nov 19.

| measure | pure RL | Lab 8, Nov 19 |
|---|---|---|
| v at limit | 42-86% of steps (median 62%) | 6.8-15.3% |
| w at limit | 5-17% | |
| saturated | 45-91% | |
| turn ratio | 0.33-0.42 | 0.77-0.86 |
| RMS | 5.45-17.58 cm | 1.88-2.90 cm |

- The time series show the worst pure-RL run (17.58 cm) against Lab 8's 1.88 cm run: v at limit 49% vs 7%, turn ratio 0.33 vs 0.86. The panels say "worst run". In v-at-limit share, that run is near the low end of the 9.
- In Gazebo (Nov 24 logs in `runs/gazebo`), pure RL scored RMS 1.75-1.88 cm, with turn-command jitter 0.525-0.619 per logged row (2 rows per 0.1 s tick) and w at +-2 rad/s on 35-48% of rows (eight: 39%). Lab 8 on the same Gazebo eight had jitter 0.013 and 0% at the limit.
- Every pure-RL real run (11 of 11, all paths) reached the goal despite 5.45-17.58 cm RMS.

**real_overlay_star / real_err_time_star**: slow star, flat floor; best run per controller (`data/real_star_runs.csv`).
- RMS:
  - Lab 8: 1.67 cm (best of 2).
  - RL+Lab 8 v3: 0.61 cm.
  - PP: 2.78 cm.
  - RL+PP v4: 1.36 cm.
  - The other residuals on this path and floor (1 run each): RL+Lab 8 v4 1.33, RL+Lab 8 Dec 9 2.61 (worse than Lab 8), RL+PP v3 1.84, RL+PP Dec 9 1.32 cm. So the two runs shown are favourable examples, not proof that every residual beats its base.
- Maximum error:
  - Lab 8: 5.63 cm at t = 40.0 s.
  - RL+Lab 8 v3: 1.72 cm at 26.05 s.
  - PP: 8.70 cm at 50.3 s.
  - RL+PP v4: 5.30 cm at 25.65 s.
- The reference pivots almost in place at 6 corners (|turn rate| up to 1.03 rad/s). The bands with |turn rate| > 0.5 are 5.6-6.8, 12.35-14.1, 21.65-24.2, 35.4-37.95, 46.25-48.75 and 54.7-57.65 s.
  - Classical per-corner error peaks fall 0.8-2.05 s after a pivot for Lab 8 and 0.1-1.8 s after for PP.
- Each of these 4 runs has 1-4 frozen-pose episodes of 0.15-0.40 s.
  - Example: Lab 8 at 33.75 s froze for 0.25 s while the error rose from 0.55 to 3.87 cm.
  - Lab 8's maximum (3.83 to 5.63 cm) ends a 0.2 s frozen stretch.
  - RL+Lab 8 v3's peak near 26 s is not at a frozen stretch.

**real_tuned / real_tuned_trace** (`data/real_tuned.csv`)
- In simulation the tuned gains looked better:
  - MuJoCo mean: Lab 8 0.19 to 0.03 cm, PP 1.03 to 0.29 cm (3.6-6.3x better).
  - Real-like mean: Lab 8 0.95 to 0.27 cm (3.5x better), PP 1.39 to 1.44 cm (no better). The tuning never saw the real-like simulator.
- On the robot:
  - Flat medians: Lab 8 1.67 vs tuned 1.26 cm (n 9 vs 5; 1.36 vs 1.26 without the floor-uncertain runs); PP 2.49 vs tuned 26.84 cm (1 of 7 reached the goal).
  - Uneven medians: Lab 8 1.95 vs tuned 4.74 cm; PP 1.48 vs tuned 15.25 cm.
  - Jitter: flat medians Lab 8 0.018 vs tuned 0.162. Over every slow-path run (flat and uneven), tuned Lab 8 0.077-0.213 (n 12) vs Lab 8 0.010-0.037 (n 13): every tuned run chatters more than every default run.
- Trace example on the slow spiral, flat floor: default run 0.81 cm with jitter 0.0099, against tuned run 1.26 cm with jitter 0.209 (reference 43.1 s; 15 s window shown).
  - For t >= 2 s, the tuned turn command oscillates with a 1.03 s dominant period (the default run's is 4.57 s). w_cmd std is 0.85 vs 0.19 rad/s.

**real_repeatability** (`data/real_repeatability.csv`)
- 29 configurations (controller x physical path x floor) were run 2 or more times.
- Median worst/best ratio is 2.59, and 17 of 29 configurations are at 2x or more.
- Within one day only (26 configurations): median 2.46, 15 at 2x or more.
- Most repeatable: RL+Lab 8 v4 on the slow spiral, 1.10x. Least: RL+PP v4 on the nominal spiral, 2.88-105.92 cm (36.7x).
- 3 configurations pool 2 days (marked † in the figure):
  - Lab 8 eight, n 4, 1.86x (Nov 19 figure8_004 x3, Dec 8 eight).
  - Lab 8 full star, n 3, 7.52x (Nov 19 random_004 8.85 cm, goal reached; Dec 6 star 66.58 and 66.02 cm, no goal).
  - Lab 8 sine slow flat, n 5, 9.94x. That spread comes entirely from the 3 floor-uncertain runs: the other 2 (Dec 8 13:25 and Dec 9) are 1.28 and 1.21 cm.
- Correction made in review: the first version grouped by logged name. It mixed the Dec 6 full-size and Dec 7 half-size "star" in one Lab 8 group (shown as 7.2x), and kept the Nov 19 eights apart from the Dec 8 eight. The counts (29, 2.59, 17) did not change.

**real_iterations**: see the session table above. Session medians fell from 15.5 and 9.8 cm (Dec 6-7, nominal paths) to 1.8 cm on the Dec 8 slow paths. The sessions ran different controllers and paths, so this is a trend, not a controlled comparison.

**real_jitter** (`data/real_jitter*.csv`)
- Gazebo jitter (gazebo_v4.md; see Definitions for the time base):

| | base | v1 | v3 | v4 |
|---|---|---|---|---|
| Lab 8 family | 0.014 | 0.284 | 0.072 | 0.014 |
| PP family | 0.021 | 0.125 | 0.336 | 0.029 |

- Real median jitter on the slow paths (flat and uneven):
  - Lab 8 family: Lab 8 0.018, tuned 0.138, v1 0.114 (1 run), Dec 9 0.111, v3 0.141, v4 0.016.
  - PP family: PP 0.050, tuned 0.112, v1 0.121 (1 run), Dec 9 0.155, v3 0.113, v4 0.050.
  - Tuned, v1, Dec 9 and v3 chatter 6.1-7.8x as much as Lab 8 (Lab 8 family) and 2.2-3.1x as much as PP (PP family).
- Within a family, jitter alone does not predict error: the log-log correlation is 0.22 for the Lab 8 family and -0.00 for the PP family.
- real_transfer uses flat-floor runs only, so its jitter medians differ slightly (for example PP 0.042, RL+PP v4 0.045).

**real_turn_follow** (all 161 real runs, `data/real_turn_follow.csv`)
- The correlation of the v-at-limit share with the turn ratio is -0.64; the correlation of the turn ratio with log RMS is -0.83.
- Turn ratio >= 0.6: n = 56, median 1.25 cm, 56/56 reached the goal, median v at limit 0.65%.
- Turn ratio < 0.6: n = 105, median 9.08 cm, 77 reached the goal, median v at limit 39.5%.
- The overall median turn ratio is 0.51.
- This is a correlation. It does not show that the speed limit causes the poor turning.

**real_scorecard**: slow paths, flat and uneven pooled (`data/real_scorecard.csv`; median cm, goal, median saturated %). The 2 RL v1 slow runs (1 per family) are left out.

| controller | median cm | goal | median saturated |
|---|---|---|---|
| RL+PP v4 | 0.99 | 7/7 | 1% |
| RL+Lab 8 v3 | 1.00 | 9/10 | 1% |
| RL+Lab 8 v4 | 1.12 | 8/8 | 0% |
| Lab 8 | 1.68 | 13/13 | 0% |
| PP | 1.98 | 7/8 | 11% |
| RL+PP Dec 9 | 2.36 | 7/9 | 22% |
| Lab 8 tuned | 3.03 | 11/12 | 36% |
| RL+PP v3 | 4.52 | 6/9 | 32% |
| RL+Lab 8 Dec 9 | 4.73 | 8/8 | 11% |
| PP tuned | 22.04 | 3/10 | 75% |

- The top 3 medians (0.99-1.12 cm) are too close to rank, given the 2.6x run-to-run spread.

**real_bag_speed** (rosbags `runs/real_lab8_figure8`, `real_rl_8`, `real_rl_eight`, `real_rl_eight_loop`; `data/real_bags.csv`)
- 7 command bursts in 4 bags match the run logs to log rounding (5e-6). `runs/real_rl_figure8` has /odom only (2758 messages), with no /cmd_vel.
- The bags are from the real-robot runs (they match the real run logs). Which machine recorded them is not in the bag metadata **(not verifiable)**.
- Commanding the 0.22 m/s limit, the robot drove 0.185-0.196 m/s under Lab 8 (4 bursts: 3 eights and 1 full star) and 0.154-0.158 m/s under pure RL. Speed comes from the pose over 0.5 s windows.
  - While v_cmd was at the limit, the median |w_cmd| per run was 0.19-0.29 rad/s for Lab 8 and 0.93-1.06 rad/s for pure RL.
- Best-fit lag from correlating the command with the /odom twist (0-0.6 s, 0.01 s steps):
  - Speed: 0.16-0.29 s under Lab 8 (correlation 0.79-0.95). For pure RL the fit is weak (correlation 0.35-0.69; lag 0.10-0.22 s), so treat its value as undetermined.
  - Turn rate: 0.01-0.16 s (correlation 0.86-0.98).
  - These lags depend on the method (the twist is noisy, see below), so treat them as rough.

**real_transfer**: flat floor, slow paths, the 10 controllers with a real-like number, 54 runs (`data/real_transfer*.csv`)
- Median transfer ratio:

| controller | ratio | median jitter (flat) |
|---|---|---|
| PP | 1.2x | 0.042 |
| Lab 8 | 1.7x | 0.018 |
| RL+Lab 8 v4 | 1.7x | 0.014 |
| RL+PP v4 | 1.9x | 0.045 |
| RL+Lab 8 v3 | 2.4x | 0.153 |
| RL+PP Dec 9 | 3.2x | 0.164 |
| Lab 8 tuned | 5.6x | 0.162 |
| RL+Lab 8 Dec 9 | 18.5x | 0.098 |
| RL+PP v3 | 18.6x | 0.139 |
| PP tuned | 18.8x | 0.111 |

- **Sorting by ratio puts the 4 smooth controllers (jitter <= 0.045) above all 6 chattering ones (>= 0.098).**
- Spearman rank correlation of the real median with the real-like mean is 0.55, and with the MuJoCo mean 0.15 (n = 10 controllers).
- The lowest single-run ratio is 0.98 (PP on the slow sine). Without the 3 floor-uncertain runs, Lab 8's ratio is 1.2x.
- A ratio also depends on its denominator. RL+Lab 8 v3 has the lowest real flat median of these 10 (0.86 cm) but a 2.4x ratio, because its simulated error is also small. A high ratio means "worse than simulated", not "worse than the others".
- RL v1 is not in this figure, because the current `classical_vs_rl.md` has no v1 row (see the policy versions above).

## IMU / terrain (run JSON `max_abs_pitch_deg`, `min_tip_margin_mm`; CSV `pitch_deg`)

| | flat (11 Dec 9 runs) | uneven (40 runs) |
|---|---|---|
| max pitch | 3.53-4.82 deg | 5.98-8.69 deg |
| time with pitch > 5 deg | 0% | 3.4-20.8% |
| min tip margin | 28.8-30.9 mm | 19.4-27.4 mm |

- `star_slow_lab8_20261209-202305` sits in runs/real, but its IMU matches the uneven runs: 7.90 deg max pitch, 6.1% of time > 5 deg, 22.1 mm tip margin. It is counted as uneven and starred in real_slow_uneven and real_tuned.

## Surprises worth telling

- **Simulation ranks controllers only partly.** The Spearman correlation of the real medians with the real-like means is 0.55, and with MuJoCo 0.15. On the robot, the gains tuned in simulation chattered (flat jitter 0.162 for tuned Lab 8 vs 0.018 for Lab 8) and transferred poorly: 5.6x (Lab 8) and 18.8x (PP) their real-like numbers. RL+Lab 8 Dec 9 (18.5x) and RL+PP v3 (18.6x) did as badly, while the smooth controllers stayed within 1.2-1.9x.
- **Reaching the goal does not mean accurate**, and the reverse also holds.
  - All 11 pure-RL runs reached the goal at 5.45-17.58 cm RMS.
  - `star_slow_rl_pp_op_20261209-184438` had 2.31 cm RMS but did not reach the goal (final error 22.05 cm).
- **Gazebo's first RL residual (v1) chattered** (jitter 0.284 vs 0.014 for Lab 8). The late-data v4 matched Lab 8 in Gazebo (0.014) and on the robot (0.016 vs 0.018).
- **Odometry, not the controller, makes some error spikes.** In 0.15-0.40 s stretches the logged pose stops updating while the reference moves on.
- **The raw /odom twist is noisy.** In the bags it jumps between a low and a high value, mostly two low messages then one high: for example 0.12-0.15 and 0.17-0.22 m/s in the Lab 8 bag 5-7 s into the eight. So the speeds here come from the pose over 0.5 s. (The first version of these notes said it alternates on every message; that was wrong.)
- **A whole uneven session is missing from the data.** `runs/slower_real_uneven` held 20 Lab 8 sine_slow runs (Dec 8 15:40:54-16:33:31; RMS 1.21-38.76 cm, median 6.18; 4 settle time over).
  - It was added in cea76c5 (Dec 9 18:47) and deleted in 8e3f3eb (19:53).
  - None of its runs are in the figures.

## Caveats (put on the slides where they matter)

- **Error source.** Every real error comes from wheel odometry, which is what the controller saw, not ground truth. Drift and wheel slip do not show up.
- **Floor uncertainty.**
  - 3 Lab 8 sine_slow flat runs (Dec 8 15:35-15:37; 12.02, 4.78, 4.31 cm) were committed together with the uneven session above (cea76c5), which started minutes later. They stay in the flat set and are bracketed "floor uncertain" (or marked ?) in real_slow_flat, real_tuned, real_repeatability and real_transfer.
  - Their turn ratios support that something was different on those runs: 0.08, 0.52 and 0.54, against 0.92-0.95 for the other 6 flat Lab 8 slow runs and 0.68-0.90 for the 4 uneven Lab 8 runs. The data cannot say whether the cause was the floor or something else.
  - 1 uneven run is inferred from its IMU.
- **Small samples.** There are 1-2 runs per path and controller (Lab 8 sine: 5), and repeat runs differ by a median 2.6x. Controllers within about 2x of each other cannot be ranked from these data.
- **Pooling.** The pooled summaries (scorecard, iterations) mix different paths and floors per controller.
- **Gazebo vs real jitter.** The time bases may differ (see Definitions); compare Gazebo values only with each other.
- **Correlation is not cause.** The turn-ratio relation is a correlation: a controller that falls behind also asks for top speed.
- **Bag data.** It exists only for the Nov 19 (Lab 8) and Nov 23 (pure RL) sessions.
- **Selected examples.** real_overlay_star, real_err_time_star, real_tuned_trace and the pure-RL time series each show one run per controller. The manifest says how each was chosen.

## Improvements / extensions the data point to

- **Score against ground truth.** track.py already supports `pose_source:=artag` (AR-tag localization; written on the terrain branch from ab62965, Dec 5, and merged into main in 338e6a2, Dec 9), but no logged run used it.
- **Put v5 on the robot.** The terrain-trained v5 residuals (6883d7d, 3a6df86) have not been run there yet. The uneven-terrain median is 2.59 cm vs 1.84 cm for the Dec 8 slow flat session, but per controller the effect is mixed (see real_slow_uneven), so a controlled flat-vs-uneven comparison is needed first.
- **Run at least 3 repeats per configuration**, interleaved within one session. The median run-to-run spread is 2.6x.
- **Make smoothness a training and tuning objective, and tune on a measured plant model.**
  - The tuning used MuJoCo with a 50 ms delay, while the bags show roughly 0.2-0.3 s speed lag under Lab 8 and about 0.19 m/s top speed.
  - In the transfer data, smooth controllers transferred 1.2-1.9x and chattering ones 2.4-18.8x.
- **Handle stale odometry.** Use message timestamps or predict through the 0.15-0.4 s frozen stretches.
