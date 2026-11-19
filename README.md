# TurtleBot3 trajectory tracking: classical vs. RL

Compares the Lab 8 point-offset controller (EECS C106A) with learned controllers
on a TurtleBot3 Burger, in simulation and on the real robot.

## Layout

| Path | What it is |
|---|---|
| `sim/tb3sim/burger.xml` | MuJoCo model of the Burger (wheel servos, rolling caster) |
| `sim/tb3sim/sim.py` | Batched closed-loop rollouts on the GPU (MJX) or an ideal unicycle, plus tracking metrics |
| `sim/tb3sim/trajectories.py` | Reference trajectories: exact Lab 8 cone paths + figure-8, random, tight, limits |
| `sim/tb3sim/controllers.py` | Lab 8 point-offset controller (JAX) |
| `sim/tb3sim/lab8_ref/trajectory.py` | The class Lab 8 planner, copied unchanged |
| `sim/sanity_check.py` | Open-loop checks of the model + simulation speed |
| `sim/benchmark_lab8.py` | Lab 8 baseline: gain sweep + held-out test, writes `runs/benchmark_lab8/` |
| `ros2_ws/src/` | ROS 2 nodes for Gazebo and the real robot (to come) |

## Setup

- Laptop (WSL2 Ubuntu 22.04, GPU): see the Laptop Setup Guide.
- Lab PC (Distrobox, ROS 2 Humble): see the Lab PC Setup Guide.

```bash
uv venv --python 3.12 .venv-sim && source .venv-sim/bin/activate
uv pip install "jax[cuda12]" -r requirements-sim.txt   # lab PC without GPU: plain "jax"
cd sim && python sanity_check.py && python benchmark_lab8.py
```
