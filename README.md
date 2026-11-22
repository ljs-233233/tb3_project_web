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
| `trajectories/*.npz` | The shared reference trajectories used by MuJoCo, Gazebo and the real robot: `eight`, `star`, `sine`, `spiral` |
| `ros2_ws/src/tb3_tracking/` | ROS 2 node: follows a trajectory file with the Lab 8 controller, logs CSV + JSON |

## Trajectories (laptop)

```bash
cd ~/tb3_project/sim && source ../.venv-sim/bin/activate
python -m tb3sim.trajectories list                 # names, duration, floor space
python -m tb3sim.trajectories view eight           # watch it in MuJoCo (--speed 3, --controller lab8_shift)
python -m tb3sim.trajectories export               # rewrite trajectories/*.npz (same files every time)
```

## Running the tracking node

Gazebo (laptop):

```bash
cd ~/tb3_project/ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch tb3_tracking sim_world.launch.py            # gui:=false for headless
ros2 run tb3_tracking track --ros-args -p use_sim_time:=true -p trajectory:=eight -p controller:=lab8
```

Real robot (lab PC, robot bringup running): same `ros2 run` line without `use_sim_time`, and
`-p log_dir:=~/tb3_project/runs/real`. Controllers: `lab8` (class code as-is) or `lab8_shift`
(robot center tracks the path). Logs go to `runs/` as `<run>.csv` and `<run>.json`.

## Setup

- Laptop (WSL2 Ubuntu 22.04, GPU): see the Laptop Setup Guide.
- Lab PC (Distrobox, ROS 2 Humble): see the Lab PC Setup Guide.

```bash
uv venv --python 3.12 .venv-sim && source .venv-sim/bin/activate
uv pip install "jax[cuda12]" -r requirements-sim.txt   # lab PC: uv pip install --no-cache jax -r requirements-sim.txt
uv pip install -r requirements-train.txt               # laptop only: RL extras (~8 GB, too big for lab quota)
cd sim && python sanity_check.py && python benchmark_lab8.py
```
