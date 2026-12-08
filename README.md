# TurtleBot3 trajectory tracking: classical vs. RL

Compares two classical trajectory trackers, the Lab 8 point-offset controller
(EECS C106A) and pure pursuit, with learned controllers on a TurtleBot3 Burger,
in simulation and on the real robot. The learned controllers are pure RL and
RLPP-style residual RL (a bounded RL correction on top of Lab 8 or of pure pursuit).

## Controllers

All of them keep the same point, 0.10 m in front of the robot center, on the
reference (the trajectory files describe that point's path), with v clipped at
0.22 m/s and w at 2.0 rad/s, and are scored the same way.

| Name | What it is | Where |
|---|---|---|
| `lab8` | Lab 8 point-offset controller (feedback linearization), k = 1 | `tb3_tracking/controllers.py` |
| `pp` | Pure pursuit on the matching center path: carrot = center reference 0.4 s ahead, w = v * 2 y_b / L_d^2, speed keeps to the reference's timing (kv = 4). Bidirectional: the center must back up at sharp corners | `tb3_tracking/pure_pursuit.py` |
| `rl` | Pure RL: a network outputs (v, w) directly | `policies/rl_pure.npz` |
| `rl_lab8` | Lab 8 + RL residual, \|dv\| <= 0.05 m/s, \|dw\| <= 0.5 rad/s | `policies/rl_lab8.npz` |
| `rl_pp` | Pure pursuit + the same bounded RL residual (the RLPP recipe) | `policies/rl_pp.npz` |

`lab8_shift` (robot center tracks the path) is also available in the ROS node.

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
| `ros2_ws/src/tb3_tracking/tb3_tracking/pure_pursuit.py` | Pure pursuit and the center reference it follows; shared by the simulation (JAX) and the node (NumPy) |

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
python train_rl.py --envs 4096 --publish             # pure RL     -> policies/rl_pure.npz, results/rl_pure_*
python train_rl.py --base lab8 --envs 4096 --publish # RL + Lab 8  -> policies/rl_lab8.npz, results/rl_lab8_*
python train_rl.py --base pp --envs 4096 --publish   # RL + PP     -> policies/rl_pp.npz,   results/rl_pp_*
python train_rl.py --eval-only ../policies/rl_lab8.npz
python test_rl_parity.py && python test_node_offline.py   # ROS node == training
```

`rl_pure.npz` was trained for 50M steps on a GPU (~15 min); `rl_lab8.npz` and `rl_pp.npz`
for 20M steps on a laptop CPU (~25 min each, `--steps 2e7 --envs 2048`).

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
python test_controller_parity.py && python test_rl_parity.py && python test_node_offline.py
```
