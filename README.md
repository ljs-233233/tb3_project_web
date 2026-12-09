# TurtleBot3 trajectory tracking: classical vs. RL

Compares two classical trajectory trackers, the Lab 8 point-offset controller
(EECS C106A) and pure pursuit, with learned controllers on a TurtleBot3 Burger,
in simulation and on the real robot, on flat floor and on uneven terrain. The learned
controllers are RLPP-style residual RL (a bounded RL correction on top of Lab 8 or of pure
pursuit); the classical ones are also tuned with Optuna on the same data, for a fair comparison.

## Controllers

All of them keep the same point, 0.10 m in front of the robot center, on the
reference (the trajectory files describe that point's path), with v clipped at
0.22 m/s and w at 2.0 rad/s, and are scored the same way.

| Name | What it is | Where |
|---|---|---|
| `lab8` | Lab 8 point-offset controller (feedback linearization), k = 1 | `tb3_tracking/controllers.py` |
| `pp` | Pure pursuit on the matching center path: carrot = center reference 0.4 s ahead, w = v * 2 y_b / L_d^2, speed keeps to the reference's timing (kv = 4). Bidirectional: the center must back up at sharp corners | `tb3_tracking/pure_pursuit.py` |
| `lab8_tuned`, `pp_tuned` | The same two, numbers tuned by Optuna on the RL training data and score (`sim/tune_classical.py`) | `tb3_tracking/controllers.py` |
| `rl_lab8` | Lab 8 + RL residual, \|dv\| <= 0.05 m/s, \|dw\| <= 0.5 rad/s ; hand-set training settings, the 2000 new paths | `policies/rl_lab8.npz` |
| `rl_pp` | Pure pursuit + the same bounded RL residual (the RLPP recipe), hand-set like `rl_lab8` | `policies/rl_pp.npz` |
| `rl_lab8_op`, `rl_pp_op` | The main flat-floor residual policies (2000 training paths, own bounds) | `policies/rl_*_op.npz` |
| `rl_lab8_smo`, `rl_pp_smo` | The same, trained on late position data (odometry over WiFi) | `policies/rl_*_smo.npz` |

`lab8_shift` (robot center tracks the path) is also available in the ROS node. Pure RL
(`rl`, `policies/rl_pure.npz`) is kept but is not part of the comparison. A policy's
controller name is its file name (`policies/rl_pp_op.npz` -> `rl_pp_op`).

Uneven terrain adds controllers that read the IMU (see [Uneven terrain](#uneven-terrain-laptop)):

| Name | What it is | Where |
|---|---|---|
| `lab8_int_terrain` | Lab 8 + integral action, gains tuned by Optuna on terrain (no IMU) | `tb3_tracking/lab8_imu.py` |
| `lab8_imu_terrain` | The same + IMU slope feed-forward: v += c_v g_fwd, w += c_w g_left | `tb3_tracking/lab8_imu.py` |
| `pp_terrain` | Pure pursuit, (tau, kv) tuned on terrain (no IMU) | `tb3_tracking/pure_pursuit.py` |
| `pp_imu_terrain` | The same + IMU slope feed-forward | `tb3_tracking/pure_pursuit.py` |
| `rl*` terrain policies | Residual RL trained on the height map; they also see the IMU tilt and the odometry twist | `policies/rl[_lab8\|_pp]_terrain{,_noimu}.npz` |

Tuned gains live in `policies/tuned_gains.json`.

## Layout

| Path | What it is |
|---|---|
| `sim/tb3sim/burger.xml` | MuJoCo model of the Burger (wheel servos, rolling caster) |
| `sim/tb3sim/sim.py` | Batched closed-loop rollouts on the GPU (MJX) or an ideal unicycle, plus tracking metrics |
| `sim/tb3sim/trajectories.py` | Makes the reference trajectories; terminal commands `list`, `export`, `view` (see below) |
| `sim/tb3sim/controllers.py` | Lab 8 point-offset controller (JAX) and the JAX wrapper of pure pursuit |
| `sim/tb3sim/runners.py` | Runs any controller (`lab8`, `pp`, `rl`, `rl_lab8`, `rl_pp`) on a batch of trajectories, same scoring |
| `sim/tb3sim/lab8_ref/trajectory.py` | The class Lab 8 planner, copied unchanged |
| `sim/sanity_check.py` | Open-loop checks of the model + simulation speed |
| `sim/benchmark_lab8.py` | Lab 8 controller on the four shared trajectories in MuJoCo (defaults, ideal model, gain k sweep); ~1 min, writes `runs/benchmark_lab8/` |
| `sim/test_controller_parity.py` | Checks the ROS node's NumPy controller equals the simulation's JAX one |
| `sim/benchmark_controllers.py` | Every controller on the four shared trajectories: MuJoCo, ideal model, and with 50-150 ms of command delay; writes `results/controllers_compare.*` |
| `sim/compare_ros_runs.py` | Compares Gazebo / real-robot runs with MJX and the kinematic model |
| `sim/test_node_offline.py` | Runs the ROS node without ROS (stub rclpy) on the ideal model; checks it equals the simulation for every controller |
| `sim/tb3sim/rl.py` | RL environment: random training paths, reset, reward; pure or residual on Lab 8 / pure pursuit (MJX on the GPU) |
| `sim/train_rl.py` | Trains an RL policy with PPO (`--base none/lab8/pp`), then tests it against Lab 8 and pure pursuit on the four shared trajectories |
| `sim/test_rl_parity.py` | Checks the ROS node runs the RL policies and pure pursuit exactly as in the simulation |
| `policies/rl_pure.npz`, `rl_lab8.npz`, `rl_pp.npz` | The trained policies (network weights, ~300 KB each) |
| `results/` | Benchmark and RL results (tables, plots, training log) |
| `trajectories/*.npz` | The shared reference trajectories used by MuJoCo, Gazebo and the real robot: `eight`, `star` (half size, 1.4 m x 0.9 m), `sine`, `spiral`; plus `star_round` (the half-size star with 10 cm round corners) and `star_full` (the original 2.7 m x 1.8 m star); and `sine_slow`, `spiral_slow`, `star_slow`, `star_round_slow` (the same shapes driven slower, so no wheel needs more than 0.17 m/s: the real Burger's wheels top out near 0.19 m/s) |
| `ros2_ws/src/tb3_tracking/` | ROS 2 node: follows a trajectory file with any of the controllers, logs CSV + JSON |
| `ros2_ws/src/tb3_tracking/tb3_tracking/live_plot.py` | ROS 2 node: live view of the robot over the ideal trajectory, saved as a GIF |
| `ros2_ws/src/tb3_tracking/tb3_tracking/plot_run.py` | Draws a run over its ideal trajectory; also turns a saved `<run>.csv` into a GIF |
| `ros2_ws/src/tb3_tracking/tb3_tracking/rl_policy.py` | What the RL policies see, residual bounds, network; shared by training (JAX) and the node (NumPy) |
| `ros2_ws/src/tb3_tracking/tb3_tracking/pure_pursuit.py` | Pure pursuit (+ IMU variant) and the center reference it follows; shared by the simulation (JAX) and the node (NumPy) |
| `ros2_ws/src/tb3_tracking/tb3_tracking/lab8_imu.py` | Lab 8 + integral + IMU feed-forward; shared by the simulation and the node |
| `ros2_ws/src/tb3_tracking/tb3_tracking/artag.py`, `pose_fusion.py`, `tag_tools.py` | AR-tag ground truth (`pose_source:=artag`): tag detection and pose, fusion with odometry, printable tag sheets and a live check |
| `ros2_ws/src/tb3_tracking/config/arena_tags.yaml` | Example tag map (measure and replace the positions) |
| `sim/tb3sim/terrain.py` | Height maps: generator (slope and curvature limits), printable courses, STL tiles, training and test worlds |
| `courses/course2.npz` | The printable course: 10 x 10 tiles of 250 mm (2.5 m), peak 95 mm, max slope 15 deg, start poses for the four trajectories (`course1.npz`: the earlier 50 mm / 12 deg course) |
| `ros2_ws/src/tb3_tracking/tb3_tracking/tip_guard.py` | Tip-over sensing from the IMU and the braking limiter of the `_imu` controllers; shared by the simulation and the node |
| `sim/tune_gains.py` | Optuna tuning of `lab8_int_terrain`, `lab8_imu_terrain`, `pp_terrain`, `pp_imu_terrain` on the training terrain |
| `sim/benchmark_terrain.py` | Every controller on held-out terrain, the course and flat floor; error split into flat / head-on slope / sideways slope |
| `sim/test_artag.py` | AR-tag pose from synthetic camera images, and the odometry fusion |

## Trajectories (laptop)

```bash
cd ~/tb3_project/sim && source ../.venv-sim/bin/activate
python -m tb3sim.trajectories list                 # names, duration, floor space
python -m tb3sim.trajectories view eight           # watch it in MuJoCo (--speed 3, --controller lab8_shift)
python -m tb3sim.trajectories export               # rewrite trajectories/*.npz (same files every time)
python -m tb3sim.trajectories view eight --controller rl   # watch the trained RL policy (also pp, rl_lab8, rl_pp)
```

## RL: pure and residual (laptop)

Pure RL (`--base none`): a neural network drives the robot directly (outputs v, w; no
controller inside). Residual RL (`--base lab8` / `--base pp`, the RLPP recipe): the
classical controller drives and the network adds a bounded correction,

    v = v_base + 0.05 * a0,   w = w_base + 0.5 * a1,   a = clip(network output, -1, 1)

so the command is never more than 0.05 m/s / 0.5 rad/s from Lab 8 or pure pursuit. Its
last layer starts near zero, so training starts from the base controller. All three see
the tracking error, the reference up to 1 s ahead and their last command (the residual
ones also see the base command), get the same reward, and are trained with PPO on
thousands of random paths in MJX. The four shared trajectories are never used for
training, only for the final test.

```bash
cd ~/tb3_project/sim && source ../.venv-sim/bin/activate
python train_rl.py --base lab8 --publish            # RL + Lab 8  -> policies/rl_lab8.npz, results/rl_lab8_*
python train_rl.py --base pp --publish              # RL + PP     -> policies/rl_pp.npz,   results/rl_pp_*
python train_rl.py --eval-only ../policies/rl_lab8.npz
python test_rl_parity.py && python test_node_offline.py   # ROS node == training
```

`rl_lab8.npz` and `rl_pp.npz` use the hand-set settings above (bounds 0.05 m/s / 0.5 rad/s,
no smoothing term, fresh pose, 50M steps) on the 2000 new paths (`--data new`, the default);
the `_op` policies use settings picked by Optuna (`tune_rl.py`) on the same paths, and the
`_smo` ones add late position data (`--late`). `rl_pure.npz` (pure RL) is kept but not compared.

## Comparison (laptop)

```bash
python benchmark_controllers.py                  # ~4 min; results/controllers_compare.{md,png}
```

Average RMS error of the 0.10 m point over the four shared trajectories, cm.
Simulation columns: `results/controllers_compare.md` (delay = commands applied that late
on the ideal model, plus a 25 ms wheel lag: a stand-in for the latency of a ROS loop,
which the MuJoCo training model does not have). Gazebo column: the real ROS 2 node on the
Gazebo Burger, all 20 runs reached the goal (`results/controllers_gazebo.md`, logs in
`runs/gazebo/`).

| controller | MuJoCo | ideal | delay 50 ms | delay 100 ms | delay 150 ms | **Gazebo** |
|---|---|---|---|---|---|---|
| Lab 8 (k=1) | 0.30 | 0.15 | 0.50 | 0.79 | 1.10 | 0.54 |
| pure pursuit (tau=0.4, kv=4) | 1.43 | 1.42 | 1.38 | 1.41 | 1.57 | 0.92 |
| pure RL | 0.08 | 0.25 | 0.32 | 0.96 | 1.67 | 1.82 |
| RL + Lab 8 | **0.07** | 0.18 | **0.18** | **0.59** | 1.11 | 0.56 |
| RL + pure pursuit | 0.55 | 0.66 | 0.55 | 0.98 | 1.58 | **0.52** |

Gazebo per trajectory (cm):

| controller | eight | star | sine | spiral |
|---|---|---|---|---|
| Lab 8 | 0.49 | 0.79 | 0.62 | 0.23 |
| pure pursuit | 0.35 | 2.38 | 0.69 | 0.27 |
| pure RL | 1.81 | 1.88 | 1.75 | 1.86 |
| RL + Lab 8 | 0.56 | **0.48** | 0.59 | 0.60 |
| RL + pure pursuit | **0.22** | 1.40 | **0.22** | **0.23** |

![comparison](results/controllers_compare.png)

What it shows:
- **Pure RL fails in ROS 2**: 0.08 cm in MuJoCo, 1.82 cm in Gazebo (3x worse than Lab 8),
  with its command at the v/w limit up to 74% of the time. It overfits MuJoCo's motor
  response and has almost no tolerance for delay (it gets worse than Lab 8 from 100 ms on).
- **The residual policies do not fail.** In Gazebo both land at Lab 8's level (RL + Lab 8
  0.56, RL + pure pursuit 0.52 vs 0.54 cm): the bounded correction keeps them near their
  base controller, as it does with simulated delay. But RL + Lab 8's MuJoCo advantage
  (0.07 cm) does not carry over, so it too learned some MuJoCo-specific behavior.
- **RL + pure pursuit is the best in Gazebo on 3 of 4 trajectories** (0.22-0.23 cm, 2-3x
  better than Lab 8 on `eight` and `sine`), and keeps its MuJoCo accuracy (0.55 -> 0.52).
  Its weak spot is `star`.
- **Pure pursuit** barely changes with delay (its lookahead acts as prediction) but is the
  least accurate in simulation, almost all of it on `star`: at sharp corners the 0.10 m
  point must swing around, and pure pursuit steers only the center. RL + pure pursuit cuts
  that error (MuJoCo 4.8 -> 2.1 cm, Gazebo 2.4 -> 1.4 cm) but its bounded correction cannot
  fix the corners fully. RL + Lab 8 is the best on `star` in Gazebo (0.48 cm).
- Gazebo's Burger does not cap the wheel speed at 6.9 rad/s like MuJoCo and the real
  motors do (pure pursuit on `star`: Gazebo 2.38 cm, ideal model without the cap 2.47, MuJoCo
  4.76), so Gazebo is kinder than the real robot to controllers that briefly ask for more.
- Next steps: run all five on the real robot ([LAB_GUIDE.md](LAB_GUIDE.md)), and add domain
  randomization (command delay, motor response) to training so the residual policies keep
  their MuJoCo gains in ROS 2.

## Uneven terrain (laptop)

The robot drives over a 3D-printed height map, always starting on flat floor. The
controllers never see the map: slopes reach them only through the IMU (gravity
direction in the robot frame). Each one is compared with and without it.

**Terrain.** Gaussian-filtered height maps whose edges ramp smoothly (0.7 m) down to the floor.
Slope is at most 15 deg and convex curvature at most 2 /m. The curvature limit comes from the
Burger's 8-10 mm ground clearance under the base plate. Under that limit a bump's steepest
slope grows with its height, so the steep patches are raised (to ~90-100 mm) until they reach
15 deg. The training world mixes 30 / 50 / 70 mm patches (7-14 deg) with 15 deg ones; the test
world has held-out 30 / 60 mm and 15 deg patches. The 5 mm grid is the single source for both
the simulation (2 cm height field) and the printed tiles.

**Tipping.** The Burger has no front caster, so it tips forward onto its nose. In MuJoCo that
happens at 17.5 deg standing still (18.2 deg from its center of mass). Braking downhill tips it
much earlier: an abrupt stop from 0.2 m/s flips it on any downhill of 12 deg or more. The `_imu`
controllers therefore run a tip guard (`tip_guard.py`). From the IMU tilt it computes where the
robot's weight plus its braking push on the ground. It then limits each change of v so that
point stays inside the wheel-caster support triangle, which means gentle braking downhill
(about 0.27 m/s^2 at 15 deg). In MuJoCo the guard turns every abrupt stop up to 15 deg into a
safe stop. Beyond about 16.5 deg nose-down it refuses to brake and lets the robot roll on
slowly. The RL policies get no guard: tipping ends their episode, and they see the IMU, so
they have to learn it. The benchmark counts tips, scrapes and runs where the caster left the
ground (the start of a forward tip).

```bash
cd ~/tb3_project/sim && source ../.venv-sim/bin/activate
python -m tb3sim.terrain stats                       # one patch: peak, max slope, curvature
python -m tb3sim.terrain course course2              # (already made) courses/course2.npz
python -m tb3sim.terrain export-tiles course2        # STL per 250 mm tile + layout.png + start poses
python -m tb3sim.terrain world --png world.png       # picture of the training world
```

The course is 100 tiles, about 172 L if printed solid. Print the tiles as hollow shells
(2-3 walls, 0-5 % infill) or cut the STLs into thinner surface shells. Tiles are named `tile_r<row>_c<col>.stl`; lay them out as in
`layout.png`. Neighbouring edges match exactly.

**Simulation.** MuJoCo height field. The underside is modeled with 5 contact spheres at
the measured clearance, so scraping and getting stuck can happen. The motor is a
velocity-PI model (XL430-like) with a torque-speed limit. There is an IMU with noise and
bias. Domain randomization (`--dr`) covers motor gains, torque, friction, mass, center of
mass, command delay and IMU bias. Tip-over (35 deg) and scraping end an RL episode and are
counted in the benchmark.

**Full runs** (each takes a while; the `--smoke` versions only check the pipeline):

```bash
python tune_gains.py --trials 1024 --publish                       # -> policies/tuned_gains.json
python train_rl.py --base lab8 --terrain --dr --publish             # residual on Lab 8 -> rl_lab8_terrain.npz
python train_rl.py --base pp --terrain --dr --publish               # residual on PP    -> rl_pp_terrain.npz
python train_rl.py --base pp --terrain --dr --no-imu --publish      # ablation, no IMU -> rl_pp_terrain_noimu.npz (same for lab8)
python benchmark_terrain.py --publish                               # -> results/terrain_eval.{md,json}
python test_controller_parity.py && python test_rl_parity.py && python test_node_offline.py && python test_artag.py
```

The benchmark includes whatever policies exist. Missing published files fall back to
`runs/rl/<name>/policy.npz`, and missing gains fall back to the defaults, marked in the
table.

**Real robot.** IMU controllers: `-p controller:=lab8_imu_terrain` (or `pp_imu_terrain`; `lab8_int_terrain` / `pp_terrain`
for the no-IMU comparison), or a terrain policy with
`-p controller:=rl_pp_terrain` (or `rl_lab8_terrain`). The node
subscribes to `/imu` (`imu_topic`) and uses the odometry twist.

**AR-tag ground truth** (`-p pose_source:=artag`, off by default). Odometry may drift on
bumps. With this flag the pose comes from tags around the course, seen by the robot's
camera and fused with odometry. It is used for control and logged next to raw odometry,
so the drift is measured. The tag map is `config/arena_tags.yaml` (measure your board
positions). Set the camera mount with `cam_xyz` / `cam_rpy`. A camera on top of the robot
sees over the bumps; the default mount just above the wheels loses tags behind them. Steps
are in [LAB_GUIDE.md](LAB_GUIDE.md#6-uneven-terrain).

## Running the tracking node

Gazebo (laptop):

```bash
cd ~/tb3_project/ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch tb3_tracking sim_world.launch.py            # gui:=false for headless
ros2 run tb3_tracking track --ros-args -p use_sim_time:=true -p trajectory:=eight -p controller:=lab8
```

Real robot (lab PC, robot bringup running): same `ros2 run` line without `use_sim_time`, and
`-p log_dir:=~/tb3_project/runs/real`. Controllers: `lab8` (class code as-is), `lab8_shift`
(robot center tracks the path), `pp` (pure pursuit; `-p pp_tau:=` / `-p pp_kv:=` to change it),
`rl`, `rl_lab8` or `rl_pp` (the trained policies in `policies/`; only NumPy is needed, no extra
install). Logs go to `runs/` as `<run>.csv` and `<run>.json`.

## Live view and GIF of a run

`live_plot` shows the robot moving over the ideal trajectory in real time and saves the run as a GIF.
`plot_run` makes the same GIF later from a saved log.

What the picture shows:
- dashed gray line: the ideal trajectory
- red line: the tracked point (0.10 m ahead of the robot for every controller except `lab8_shift`, where it is the robot center)
- faint blue line: the robot center
- blue circle: the robot and its heading
- black ring: where the reference says the tracked point should be now; the line joining it to the red dot is the error
- top-left box: time, current error, RMS and max error (cm)

How it works: `track` publishes the ideal path (`/tracking/reference_path`) and, every 0.05 s, the robot
pose, tracked point and reference point (`/tracking/state`). `live_plot` only listens to those topics, so it
shows exactly what the controller uses, and its error numbers match the log.

### Lab PC (real robot)

Do the robot setup in [LAB_GUIDE.md](LAB_GUIDE.md) first: robot bringup running, the same `ROS_DOMAIN_ID` in
every terminal. Then:

1. Rebuild once after `git pull` (this adds the `live_plot` and `plot_run` commands):

   ```bash
   cd ~/tb3_project && git pull
   source /opt/ros/humble/setup.bash
   cd ros2_ws && colcon build --symlink-install && source install/setup.bash
   python3 -c "import matplotlib" || pip install --user matplotlib   # needed for drawing
   ```

2. **Terminal 1, the viewer.** Enter Distrobox, `export ROS_DOMAIN_ID=...`, source both setup files, then:

   ```bash
   ros2 run tb3_tracking live_plot --ros-args -p out:=~/tb3_project/runs/real/eight_lab8.gif
   ```

   It prints `Waiting for the track node...`.

3. **Terminal 2, the run.** Same setup, then start the run as usual:

   ```bash
   ros2 run tb3_tracking track --ros-args -p trajectory:=eight -p controller:=lab8 -p log_dir:=~/tb3_project/runs/real
   ```

   A window opens with the robot moving over the path.

4. When the robot stops, wait about 3 s. `live_plot` writes the GIF and exits. Writing takes roughly as long
   as the run itself: about 25 s for `eight`, over a minute for `star`. Ctrl+C in terminal 1 also saves
   whatever has been recorded so far.
5. For the next run, start `live_plot` again with a new `out` name, e.g. `eight_rl.gif`, then run `track`.

The GIFs land in `runs/real/` next to the logs, so they are pushed with them (step 5 of the lab guide).

If no window appears, e.g. in an ssh session or Distrobox without a display, add `-p show:=false`. It still
records the run and writes the GIF; you just don't see it live.

### Laptop (Gazebo)

Same two terminals, with sim time:

```bash
ros2 launch tb3_tracking sim_world.launch.py                                  # terminal 0
ros2 run tb3_tracking live_plot --ros-args -p use_sim_time:=true -p out:=~/tb3_project/runs/gazebo/eight_lab8.gif
ros2 run tb3_tracking track --ros-args -p use_sim_time:=true -p trajectory:=eight -p controller:=lab8 -p log_dir:=~/tb3_project/runs/gazebo
```

### GIF from a saved log (no robot needed)

Every `track` run writes `<run>.csv` and `<run>.json`. To make a GIF from them afterwards, on the lab PC or
the laptop:

```bash
ros2 run tb3_tracking plot_run ~/tb3_project/runs/real/eight_lab8_20261123-101500.csv
# no ROS sourced (e.g. laptop venv): python ros2_ws/src/tb3_tracking/tb3_tracking/plot_run.py runs/real/<run>.csv
```

The GIF is saved next to the CSV with the same name. Options: `--out file.gif`, `--speed 2` (2x playback),
`--fps 10`, `--show` (also open the final frame in a window).

### `live_plot` options

| Parameter | Default | Meaning |
|---|---|---|
| `out` | `~/tb3_project/runs/live/live_<time>.gif` | Where the GIF is written |
| `out_dir` | `~/tb3_project/runs/live` | Folder for the default name |
| `show` | `true` | Live window; `false` = record only (no display needed) |
| `speed` | `1.0` | GIF playback speed (1 = real time, 2 = twice as fast) |
| `fps` | `10` | GIF frames per second |
| `idle_timeout` | `3.0` | Seconds without updates after the run that count as "run over" |
| `refresh_hz` | `10` | Live window redraw rate |

Troubleshooting:
- **Stuck at `Waiting for the track node...`.** `track` has not started, or the two terminals have
  different `ROS_DOMAIN_ID` / sourcing.
- **Started `live_plot` after `track`.** It still gets the path, but only the rest of the run. Start it first.
- **`No module named matplotlib`.** Run `pip install --user matplotlib`.

## Setup

- Laptop (WSL2 Ubuntu 22.04, GPU): see the Laptop Setup Guide.
- Lab PC (Distrobox, ROS 2 Humble): see the Lab PC Setup Guide.

```bash
uv venv --python 3.12 .venv-sim && source .venv-sim/bin/activate
uv pip install "jax[cuda12]" -r requirements-sim.txt   # lab PC: uv pip install --no-cache jax -r requirements-sim.txt
uv pip install -r requirements-train.txt               # laptop only: RL extras (~8 GB, too big for lab quota)
cd sim && python sanity_check.py && python benchmark_lab8.py
python test_controller_parity.py && python test_rl_parity.py && python test_node_offline.py && python test_artag.py
```
