# TurtleBot3 trajectory tracking: classical vs. RL

Compares the Lab 8 point-offset controller (EECS C106A) with learned controllers
on a TurtleBot3 Burger, in simulation and on the real robot.

## Layout

| Path | What it is |
|---|---|
| `sim/tb3sim/burger.xml` | MuJoCo model of the Burger (wheel servos, rolling caster) |
| `sim/tb3sim/sim.py` | Batched closed-loop rollouts on the GPU (MJX) or an ideal unicycle, plus tracking metrics |
| `sim/tb3sim/trajectories.py` | Makes the reference trajectories; terminal commands `list`, `export`, `view` (see below) |
| `sim/tb3sim/controllers.py` | Lab 8 point-offset controller (JAX) |
| `sim/tb3sim/lab8_ref/trajectory.py` | The class Lab 8 planner, copied unchanged |
| `sim/sanity_check.py` | Open-loop checks of the model + simulation speed |
| `sim/benchmark_lab8.py` | Lab 8 controller on the four shared trajectories in MuJoCo (defaults, ideal model, gain k sweep); ~1 min, writes `runs/benchmark_lab8/` |
| `sim/test_controller_parity.py` | Checks the ROS node's NumPy controller equals the simulation's JAX one |
| `sim/compare_ros_runs.py` | Compares Gazebo / real-robot runs with MJX and the kinematic model |
| `sim/tb3sim/rl.py` | RL environment: random training paths, reset, reward (pure RL, MJX on the GPU) |
| `sim/train_rl.py` | Trains the pure-RL policy with PPO, then tests it against Lab 8 on the four shared trajectories |
| `sim/test_rl_parity.py` | Checks the ROS node runs the RL policy exactly as trained |
| `policies/rl_pure.npz` | The trained pure-RL policy (network weights, ~300 KB) |
| `results/` | Benchmark and RL results (tables, plots, training log) |
| `trajectories/*.npz` | The shared reference trajectories used by MuJoCo, Gazebo and the real robot: `eight`, `star`, `sine`, `spiral` |
| `ros2_ws/src/tb3_tracking/` | ROS 2 node: follows a trajectory file with Lab 8 or the RL policy, logs CSV + JSON |
| `ros2_ws/src/tb3_tracking/tb3_tracking/live_plot.py` | ROS 2 node: live view of the robot over the ideal trajectory, saved as a GIF |
| `ros2_ws/src/tb3_tracking/tb3_tracking/plot_run.py` | Draws a run over its ideal trajectory; also turns a saved `<run>.csv` into a GIF |
| `ros2_ws/src/tb3_tracking/tb3_tracking/rl_policy.py` | What the RL policy sees + its network; shared by training (JAX) and the node (NumPy) |

## Trajectories (laptop)

```bash
cd ~/tb3_project/sim && source ../.venv-sim/bin/activate
python -m tb3sim.trajectories list                 # names, duration, floor space
python -m tb3sim.trajectories view eight           # watch it in MuJoCo (--speed 3, --controller lab8_shift)
python -m tb3sim.trajectories export               # rewrite trajectories/*.npz (same files every time)
python -m tb3sim.trajectories view eight --controller rl   # watch the trained RL policy
```

## Pure RL (laptop)

A neural network drives the robot directly (outputs v, w; no Lab 8 inside). It sees
its tracking error, the reference up to 1 s ahead and its last command, and is trained
with PPO on thousands of random paths in MJX. The four shared trajectories are never
used for training, only for the final test against Lab 8 (same simulator, same limits,
same scored point 0.10 m ahead of the robot).

```bash
cd ~/tb3_project/sim && source ../.venv-sim/bin/activate
python train_rl.py --envs 4096 --publish      # ~15 min; writes runs/rl/pure_ppo/, policies/rl_pure.npz, results/rl_pure_*
python train_rl.py --eval-only ../policies/rl_pure.npz
python test_rl_parity.py                       # ROS node == training
```

Current result (`results/rl_pure_eval.md`, `results/rl_pure_gazebo.md`): average RMS
0.08 cm for RL vs 0.30 cm for Lab 8 in MuJoCo, but 1.83 cm vs 0.56 cm in Gazebo: the
policy overfits MuJoCo's motor response (no domain randomization yet).
Real-robot runs: see [LAB_GUIDE.md](LAB_GUIDE.md).

## Running the tracking node

Gazebo (laptop):

```bash
cd ~/tb3_project/ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch tb3_tracking sim_world.launch.py            # gui:=false for headless
ros2 run tb3_tracking track --ros-args -p use_sim_time:=true -p trajectory:=eight -p controller:=lab8
```

Real robot (lab PC, robot bringup running): same `ros2 run` line without `use_sim_time`, and
`-p log_dir:=~/tb3_project/runs/real`. Controllers: `lab8` (class code as-is), `lab8_shift`
(robot center tracks the path) or `rl` (the trained policy in `policies/rl_pure.npz`; only
NumPy is needed, no extra install). Logs go to `runs/` as `<run>.csv` and `<run>.json`.

## Live view and GIF of a run

`live_plot` shows the robot moving over the ideal trajectory in real time and saves the run as a GIF.
`plot_run` makes the same GIF later from a saved log.

What the picture shows:
- dashed gray line: the ideal trajectory
- red line: the tracked point (0.10 m ahead of the robot for `lab8` / `rl`, the robot center for `lab8_shift`)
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
```
