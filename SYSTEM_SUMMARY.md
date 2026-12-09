# System summary: trajectory tracking on uneven terrain (branch UevenTerrain)

This branch contains everything from `real-time-tracking`: pure pursuit, residual RL
(`rl_lab8`, `rl_pp`), runners, live_plot and the Gazebo results. On top of that, it adds
uneven terrain, IMU-aware controllers, tip-over protection and AR-tag ground truth. MPC was
dropped.

## How it works

**Task.** Every controller keeps the same point, 0.10 m ahead of the robot, on a reference
path, within the same limits (|v| <= 0.22 m/s, |w| <= 2 rad/s). Every run starts on flat
floor. Actuation is `/cmd_vel` only. The controllers never see the terrain; slopes reach them
only through the IMU (the direction of gravity in the robot frame, `grav`).

**Terrain** (`sim/tb3sim/terrain.py`)
- Gaussian-filtered random height maps. Their edges ramp down to the floor over 0.7 m.
- Limits: slope <= 15 deg and convex curvature <= 2 /m. The curvature limit comes from the
  Burger's 8-10 mm ground clearance.
- Steep patches are raised (to about 90-100 mm) until they reach the full 15 deg.
- A single 5 mm grid feeds both the simulation (2 cm height field) and the printed STL tiles
  (250 mm).
- Training world: 16 patches of 30/50/70 mm (7-14 deg) and 15 deg.
- Held-out test world: 30/60 mm and 15 deg patches, the printed course, and a flat zone.
- Printed course `courses/course2.npz`: 10 x 10 tiles (2.5 m), peak 95 mm, max slope 15.0
  deg, with recorded start poses for the four trajectories. `course1.npz` is the older
  50 mm / 12 deg course.

**Simulation** (`sim/tb3sim/sim.py`, MuJoCo MJX on the GPU)
- Height-field ground. The base plate is modeled with 5 contact spheres at the measured
  clearance.
- Velocity-PI motor model (XL430-like) with a torque-speed limit.
- IMU with noise and bias.
- Domain randomization: motor gains and torque, delay, friction, mass, center of mass
  (+-5 mm) and IMU bias.
- Events: tip-over (tilt > 35 deg), scrape (base plate touches the ground), and caster
  lifted (> 5 mm, the start of a forward tip).

**Tipping and the tip guard** (`tb3_tracking/tip_guard.py`)
- The Burger stands on two wheels and a rear caster, with no front support.
- Static forward tip: 17.5 deg in MuJoCo, 18.2 deg from the center of mass (3.05 cm behind
  the axle, 9.28 cm up).
- Braking downhill tips it much earlier: an abrupt stop from 0.2 m/s flips it on any
  downhill of 12 deg or more.
- The guard computes the tipping point: where gravity plus the robot's acceleration, acting
  through the center of mass, meets the ground. It limits each change of v so this point
  stays at least 3 mm inside the wheel-caster triangle, and limits w so turning keeps it
  inside sideways.
- In MuJoCo the guard turns every abrupt stop on 12-15 deg downhills into a safe stop (caster
  lift 0.3 mm or less, versus a flip without the guard). Past about 16.5 deg nose-down it
  refuses to brake and rolls on slowly (0.12 m/s at 16 deg) instead of flipping.
- The node logs the IMU tip margin every tick (`tip_margin_mm`) and warns once below 5 mm.

**Controllers.** The NumPy code runs on the robot and the same code runs under JAX in the
simulation; parity tests check they give the same output.

| name | what | IMU |
|---|---|---|
| `lab8` | class Lab 8 point-offset controller, k = 1 | no |
| `lab8_int_terrain` | Lab 8 + integral action, Optuna-tuned on the terrain | no |
| `lab8_imu_terrain` | the same + slope feed-forward (v += c_v g_fwd, w += c_w g_left) + tip guard | yes |
| `pp` | pure pursuit on the center path (tau 0.4 s, kv 4) | no |
| `pp_terrain` | pure pursuit, (tau, kv) tuned | no |
| `pp_imu_terrain` | the same + slope feed-forward + tip guard | yes |
| `rl` | pure RL (network outputs v, w) | terrain policies see grav and odometry speed |
| `rl_lab8`, `rl_pp` | bounded RL residual (+-0.05 m/s, +-0.5 rad/s) on Lab 8 / pure pursuit | the same |

RL terrain policies (`train_rl.py --terrain --dr [--base lab8|pp] [--no-imu]`):
- Trained with PPO in MJX on the training world, starting on flat floor next to the terrain,
  with the path rotated at random.
- The reward is unchanged. Tipping or scraping ends the episode, so the policies have to
  learn to avoid tipping themselves; they get no guard.
- Observation version 2 adds grav (forward and left parts) and the odometry (v, w).
- All existing policy files still load.

**Tuning** (`sim/tune_gains.py`): Optuna TPE in batches on the GPU, on the training world
with domain randomization. The objective is RMS (cm) + 50 x tipped + 20 x scraped + 5 x
caster lifted + 2 x time at the v/w limits. The final pick re-evaluates the top trials.

**Benchmark** (`sim/benchmark_terrain.py`): every controller and policy on the held-out
world. It reports RMS per condition, RMS split into flat / head-on slope / sideways slope
(from the IMU), and counts of tips, scrapes and caster lifts.

**Robot** (`ros2 run tb3_tracking track`)
- Controllers: all of the above. Gains come from `policies/tuned_gains.json`; terrain
  policies are loaded via `-p policy:=...`.
- Subscribes to `/imu` and uses the odometry twist.
- `-p pose_source:=artag` (off by default): AR tags seen by the robot's camera, fused with
  odometry. Used for control and logged next to raw odometry.
- `tag_tools` makes printable tag sheets and does a live coverage check.

**Tests (all pass):**
- `test_controller_parity.py`: Lab 8, lab8_imu_terrain, pp_imu_terrain, tip guard (NumPy vs JAX < 1e-9).
- `test_rl_parity.py`: pure, residual and observation-v2 policies, node Policy vs sim.
- `test_node_offline.py`: the real node without ROS matches the simulation within 0.01 cm for
  all 9 controllers.
- `test_artag.py`: tag pose median 1.2 cm; fusion RMS 1.6 cm.
- Flat MuJoCo regression: the teammate's table reproduces exactly (Lab 8 0.30, pp 1.43,
  rl 0.08, rl_lab8 0.07, rl_pp 0.55 cm).

## Shortened-run results (not conclusions)

Tuning: `--smoke` (32 trials). RL: 15M steps each, terrain + IMU + domain randomization.
Benchmark: `--smoke` (2 placements). RMS in cm.

| controller | 30 mm | 60 mm | 15 deg | course | flat |
|---|---|---|---|---|---|
| lab8 | 0.24 | 0.45 | 0.44 | 3.10 | 0.20 |
| lab8_int_terrain / lab8_imu_terrain | 0.11 | 1.18 | 0.19 | 4.0 | 0.09 |
| pp | 1.49 | 1.66 | 1.58 | 2.39 | 1.45 |
| pp_terrain / pp_imu_terrain | 1.70 / 1.61 | 1.89 / 2.14 | 1.82 / 1.78 | 2.42 / 2.47 | 1.65 / 1.50 |
| rl (flat-trained) | 0.08 | 0.26 | 0.15 | 26.9 | 0.07 |
| rl_lab8 / rl_pp (flat-trained) | 0.06 / 0.56 | 0.35 / 0.78 | 0.16 / 0.63 | 3.8 / 3.2 | 0.07 / 0.54 |
| rl terrain+IMU (best at 7M) | 0.33 | 0.54 | 0.35 | 62.2 | 0.33 |
| rl_lab8 terrain+IMU (best at 8M) | 0.10 | 0.39 | 0.17 | 3.7 | 0.09 |
| rl_pp terrain+IMU (best at 13M) | 0.66 | 0.87 | 0.72 | **2.77** | 0.64 |

No run tipped, scraped or lifted its caster. The course column is dominated by `star`:
every controller loses 8-16 cm RMS (up to 30-60 cm) on it. The cause is wheel slip, not
control. Turning while climbing a 13-15 deg slope unloads the drive wheels (the weight moves
to the caster). In MuJoCo, at w = 1 rad/s the robot covers 0.11 m/s instead of 0.16 m/s on
flat, and at w = 2 rad/s it almost stops. `star`'s sharp corners on the steep hill hit
exactly this.

Is RL learning in the right direction? (15M steps)
- **Residual on pure pursuit: yes.** Validation RMS improved steadily (1.61 to 1.44 cm). It
  beats its base controller everywhere (0.64-0.87 vs 1.45-1.66 cm), has the best course score
  of all controllers (2.77), and its head-on-slope RMS (4.76) is second only to plain Lab 8 (4.38). It is still improving
  slowly, so the full run should help.
- **Residual on Lab 8: yes, but it plateaued early.** Validation went from 0.59 to 0.53 cm by
  about 5M steps. It beats Lab 8 on every patch (for example 0.17 vs 0.44 cm on 15 deg), but
  not the flat-trained `rl_lab8`. The IMU benefit is not visible yet.
- **Pure RL: not yet.** The training reward rises (0.08 to 0.85) and the training error falls
  to 0.4 cm. But validation on long paths is noisy (3-8 cm, no trend), and it runs away on the
  course `star` (2.5 m). It tracks well within 10 s episodes but does not recover once it
  loses the path on steep ground. It needs a longer run and probably longer episodes, or more
  starts from off-path.
- Smoke tuning found no IMU feed-forward gain for Lab 8 (c_v = c_w = 0 was picked). For pure
  pursuit it picked c_w = 1.15, which helped on the tuning set but not on the benchmark.

## Open concerns (not addressed in this change)

From the tip-over and steepness discussion:
1. **Real tip angle and center of mass are unmeasured.** The guard and the simulation use the
   CAD/MuJoCo center of mass. If the real one sits more than ~5 mm further forward, 15 deg
   downhills are unsafe even standing still. Measure it with a tilt board (LAB_GUIDE step 6).
2. **No hardware fix.** Ballast at the back or a front caster/skid would raise the tip angle
   most; nothing was changed on the robot.
3. **No reverse or diagonal descents.** Going down backward (caster downhill, ~28 deg limit)
   or across the slope would avoid nose-down tipping. The classical controllers follow the
   path heading, and the RL policies have not shown this.
4. **No balancing.** Catching a tip by accelerating, Segway-style, is not feasible through a
   20 Hz `/cmd_vel` and the motor's own speed loop; not attempted.
5. **The guard assumes the motor follows the commanded speed ramp**, as in the sim's PI
   model. The real XL430 firmware (profile acceleration, latency) may differ, so check the
   braking behavior on the robot.
6. **Traction on slopes.** Turning while climbing 13-15 deg slips badly (the `star` result
   above). No traction limiter exists; a limit on w from the IMU, like the tip guard, or
   course placement that avoids sharp turns on steep ground would help. Real tire friction
   is also unknown (randomized 0.6-1.2).
7. **Front overhang clearance.** The sim's base-plate spheres reach 0.025 m ahead of the axle;
   the real plate reaches 0.037 m. Only convex curvature is limited, so a concave slope
   change could touch the front lip on the real robot even when the sim shows no scrape.
8. **Printing.** course2 is 100 tiles, about 172 L solid and up to 97 mm tall; print hollow
   shells. It needs a 2.5 m square plus margins, and the example tag map is laid out for
   the old 1.5 m course.
9. **The benchmark never stresses the tip guard.** No controller tipped on the shared
   trajectories (they never brake hard downhill), so `lab8_imu_terrain` equals `lab8_int_terrain` there. A
   stop-on-downhill test case would show the guard's value.

Runs and results still missing:

10. **Gains and policies are smoke or partial only.** Full runs for a teammate:
    `tune_gains.py --trials 1024 --publish`; `train_rl.py --terrain --dr [--base lab8|pp]
    [--no-imu] --publish` (six policies, including the no-IMU ablations, which were not
    trained here); `benchmark_terrain.py --publish`.
11. **Pure RL on 15 deg terrain is not robust yet** (see above).
12. **Not yet tried outside MuJoCo.** Terrain was not run in Gazebo, and nothing ran on the
    robot. AR tags were tested on synthetic images only.
13. **Git history.** `real-time-tracking` was merged by content; a `git merge -s ours`
    records it in the history.
