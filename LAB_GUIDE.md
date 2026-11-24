# Lab guide: Lab 8 vs pure RL on the real TurtleBot

Runs both controllers on the four shared trajectories on the real Burger and logs
every run, so the results can be compared with the simulation on the laptop.
Assumes the lab PC is set up as in the Lab PC Setup Guide (Distrobox, ROS 2 Humble,
`~/tb3_project` cloned).

| Controller | What it is |
|---|---|
| `lab8` | Class Lab 8 point-offset controller (k1 = k2 = 1, l = 0.10 m) |
| `rl` | Pure RL: a neural network (`policies/rl_pure.npz`) trained in MuJoCo, outputs v and w directly. Same limits (0.22 m/s, 2.0 rad/s) and same tracked point (0.10 m ahead of the robot). Needs only NumPy; nothing to install. |

## 1. Get the latest code (lab PC, inside Distrobox)

```bash
cd ~/tb3_project && git pull
source /opt/ros/humble/setup.bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
ls ~/tb3_project/policies/rl_pure.npz          # the RL policy must be there
```

## 2. Start the robot

Follow the robot usage guide: set the same `ROS_DOMAIN_ID` as the robot in every
terminal, ssh into the robot, and start the bringup:

```bash
ros2 launch turtlebot3_bringup robot.launch.py   # on the robot
```

Then, on the lab PC (new terminal: enter Distrobox, `export ROS_DOMAIN_ID=...`,
`source /opt/ros/humble/setup.bash && source ~/tb3_project/ros2_ws/install/setup.bash`):

```bash
ros2 topic list | grep -E "odom|cmd_vel"          # expect /odom and /cmd_vel
ros2 topic echo /odom --once                      # robot pose arrives
```

If the topics have a namespace (e.g. `/tb3_1/odom`), add
`-p odom_topic:=/tb3_1/odom -p cmd_topic:=/tb3_1/cmd_vel` to every run below.

## 3. Floor space

The path starts where the robot stands, in the direction it faces. Space needed
around the robot's starting spot (plus ~0.3 m margin):

| Trajectory | Time | Back | Forward | Right | Left |
|---|---|---|---|---|---|
| `sine` | 21 s | 0.1 m | 2.3 m | 0.3 m | 0.2 m |
| `eight` | 24 s | 0.7 m | 0.5 m | 0.6 m | 0.6 m |
| `spiral` | 38 s | 0.6 m | 0.7 m | 0.6 m | 1.1 m |
| `star` | 75 s | 0.2 m | 2.5 m | 1.8 m | 0 m |

## 4. Run

Put the robot at the start, facing the open space, then run one line. The node
waits for odometry, drives the path, stops the robot and writes the log.
**Ctrl+C stops the robot at any time** (it sends zero velocity). Run the shortest
ones first; do each trajectory with both controllers from the same starting spot.

```bash
cd ~/tb3_project
ros2 run tb3_tracking track --ros-args -p trajectory:=sine   -p controller:=lab8 -p log_dir:=~/tb3_project/runs/real
ros2 run tb3_tracking track --ros-args -p trajectory:=sine   -p controller:=rl   -p log_dir:=~/tb3_project/runs/real
ros2 run tb3_tracking track --ros-args -p trajectory:=eight  -p controller:=lab8 -p log_dir:=~/tb3_project/runs/real
ros2 run tb3_tracking track --ros-args -p trajectory:=eight  -p controller:=rl   -p log_dir:=~/tb3_project/runs/real
ros2 run tb3_tracking track --ros-args -p trajectory:=spiral -p controller:=lab8 -p log_dir:=~/tb3_project/runs/real
ros2 run tb3_tracking track --ros-args -p trajectory:=spiral -p controller:=rl   -p log_dir:=~/tb3_project/runs/real
ros2 run tb3_tracking track --ros-args -p trajectory:=star   -p controller:=lab8 -p log_dir:=~/tb3_project/runs/real
ros2 run tb3_tracking track --ros-args -p trajectory:=star   -p controller:=rl   -p log_dir:=~/tb3_project/runs/real
```

At the end each run prints its error, e.g.
`Done (goal reached). Center RMS ... offset-point RMS 0.85 cm. Log: ...`.
The offset-point RMS is the number to compare (it is what both controllers aim to
keep on the path). For reference, in MuJoCo:

| | eight | star | sine | spiral |
|---|---|---|---|---|
| Lab 8, sim RMS (cm) | 0.22 | 0.53 | 0.32 | 0.12 |
| Pure RL, sim RMS (cm) | 0.04 | 0.18 | 0.05 | 0.04 |
| Lab 8, Gazebo RMS (cm) | 0.51 | 0.75 | 0.65 | 0.32 |
| Pure RL, Gazebo RMS (cm) | 1.76 | 2.04 | 1.82 | 1.70 |

The RL policy is very accurate in MuJoCo (where it was trained) but ~3x worse than
Lab 8 in Gazebo: it learned MuJoCo's motor response. The real robot will show which
simulator it resembles. Both controllers finished every Gazebo run safely.
(Full tables: `results/benchmark_lab8_summary.md`, `results/rl_pure_eval.md`,
`results/rl_pure_gazebo.md`.)

Real-robot errors will be larger (odometry, wheel slip, delays); the question is
which controller loses more. Repeat a run if something went wrong (bumped, ran out
of floor); a bad run can be deleted from `runs/real/`.

### Live view and GIF (optional)

In a second terminal (same Distrobox setup and `ROS_DOMAIN_ID`), start the viewer **before** each `track` run:

```bash
ros2 run tb3_tracking live_plot --ros-args -p out:=~/tb3_project/runs/real/eight_lab8.gif
```

A window shows the robot moving over the ideal trajectory (dashed) in real time, with the current and RMS
error. When the run ends it writes the GIF (real-time playback; `-p speed:=2.0` for 2x) and exits; start it
again for the next run. Without a display add `-p show:=false` (it still records the GIF). GIFs can also be
made afterwards from any log: `ros2 run tb3_tracking plot_run ~/tb3_project/runs/real/<run>.csv`.
If it fails with `No module named matplotlib`: `pip install --user matplotlib`.

## 5. Push the logs

```bash
cd ~/tb3_project
git add -f runs/real
git commit -m "Real robot runs: Lab 8 vs pure RL"
git push
```

On the laptop: `git pull`, then
`cd sim && source ../.venv-sim/bin/activate && python compare_ros_runs.py ../runs/real`
prints the real-robot error next to the same run in simulation.

## If something goes wrong

| Problem | Fix |
|---|---|
| Node says "Waiting for odometry..." forever | Bringup not running, wrong `ROS_DOMAIN_ID`, or namespaced topics (see step 2) |
| `policies/rl_pure.npz not found` | `git pull` again; or pass `-p policy:=/path/to/rl_pure.npz` |
| Robot drives off / oscillates | Ctrl+C; note which trajectory and controller; the log is still written |
| Robot doesn't move but node runs | Check `ros2 topic echo /cmd_vel` while running; check the robot battery |
