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

Live view + GIF: start `ros2 run tb3_tracking live_plot` in another terminal before `track`. It draws the
robot moving over the ideal trajectory in real time and writes `runs/live/live_<time>.gif` when the run ends
(`-p out:=eight.gif`, `-p speed:=2.0` for a 2x GIF, `-p show:=false` without a display). A GIF of a saved
log, no ROS needed: `ros2 run tb3_tracking plot_run runs/real/<run>.csv` (or `python plot_run.py <run>.csv`).

## Setup

- Laptop (WSL2 Ubuntu 22.04, GPU): see the Laptop Setup Guide.
- Lab PC (Distrobox, ROS 2 Humble): see the Lab PC Setup Guide.

```bash
uv venv --python 3.12 .venv-sim && source .venv-sim/bin/activate
uv pip install "jax[cuda12]" -r requirements-sim.txt   # lab PC: uv pip install --no-cache jax -r requirements-sim.txt
uv pip install -r requirements-train.txt               # laptop only: RL extras (~8 GB, too big for lab quota)
cd sim && python sanity_check.py && python benchmark_lab8.py
```
