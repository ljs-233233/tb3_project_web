# Lab guide: Lab 8, pure pursuit and RL on the real TurtleBot

Runs five controllers on the four shared trajectories on the real Burger and logs
every run (plus a GIF of it), so the results can be compared with the simulation
on the laptop. Assumes the lab PC is set up as in the Lab PC Setup Guide
(Distrobox, ROS 2 Humble, `~/tb3_project` cloned).

All five keep the same point, 0.10 m in front of the robot center, on the path, with
the same limits (0.22 m/s, 2.0 rad/s). The RL ones need only NumPy; nothing to install.

| Controller | What it is |
|---|---|
| `lab8` | Class Lab 8 point-offset controller (k1 = k2 = 1, l = 0.10 m) |
| `pp` | Pure pursuit: steers along the arc to a point on the path 0.4 s ahead (kv = 4 keeps it on schedule). It follows the center path that keeps the 0.10 m point on the reference, and can back up at sharp corners |
| `rl_lab8` | Lab 8 + a bounded RL correction (`policies/rl_lab8.npz`, \|dv\| <= 0.05 m/s, \|dw\| <= 0.5 rad/s): never far from Lab 8 |
| `rl_pp` | Pure pursuit + the same bounded RL correction (`policies/rl_pp.npz`, the RLPP recipe) |
| `rl` | Pure RL: a neural network (`policies/rl_pure.npz`) trained in MuJoCo, outputs v and w directly |

## 1. Get the latest code (lab PC, inside Distrobox)

This work is on the `UevenTerrain` branch (it includes everything from `real-time-tracking`):

```bash
cd ~/tb3_project && git fetch && git checkout UevenTerrain && git pull
source /opt/ros/humble/setup.bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
ls ~/tb3_project/policies/                    # rl_pure.npz, rl_lab8.npz, rl_pp.npz must be there
python3 -c "import matplotlib" || pip install --user matplotlib   # for the live view / GIFs
```

The rebuild is needed once after pulling: it adds the `live_plot` and `plot_run` commands.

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

Keep the full margin for `pp` on `star`: it cuts the sharp corners by up to ~13 cm in simulation.

## 4. Run

Put the robot at the start, facing the open space. The node waits for odometry,
drives the path, stops the robot and writes the log. **Ctrl+C stops the robot at
any time** (it sends zero velocity). Run the shortest trajectories first, and do each
trajectory with every controller from the same starting spot.

The loop below does all 20 runs (4 trajectories x 5 controllers, ~13 min of driving),
pausing before each one so you can put the robot back. For each run it also starts
the live view in the background, which shows the robot over the ideal path and saves
`runs/real/<trajectory>_<controller>.gif` when the run ends. Pure RL goes last on each
trajectory: it is the one that oscillated in Gazebo.

```bash
cd ~/tb3_project
for traj in sine eight spiral star; do
  for ctrl in lab8 pp rl_lab8 rl_pp rl; do
    read -p "Put the robot at the start for $traj / $ctrl, then press Enter "
    ros2 run tb3_tracking live_plot --ros-args -p out:=$HOME/tb3_project/runs/real/${traj}_${ctrl}.gif &
    sleep 2                                          # let the viewer subscribe first
    ros2 run tb3_tracking track --ros-args -p trajectory:=$traj -p controller:=$ctrl -p log_dir:=~/tb3_project/runs/real
    echo "Writing the GIF..."; wait                  # live_plot exits once the GIF is saved
  done
done
```

Writing a GIF takes about as long as the run (over a minute for `star`); reposition the
robot meanwhile. Without a display (ssh), add `-p show:=false` to the `live_plot` line:
it still records the GIF. To skip GIFs, delete the `live_plot`, `sleep` and `wait` lines.
Ctrl+C during a run stops the robot; press it again to leave the loop.

Or one run at a time, e.g.
`ros2 run tb3_tracking track --ros-args -p trajectory:=sine -p controller:=rl_lab8 -p log_dir:=~/tb3_project/runs/real`.

At the end each run prints its error, e.g.
`Done (goal reached). Center RMS ... offset-point RMS 0.85 cm. Log: ...`.
The offset-point RMS is the number to compare (it is what every controller aims to
keep on the path). For reference, RMS error in cm, in MuJoCo (where the RL policies
were trained) and in Gazebo (the same ROS 2 node, simulated Burger):

| | eight | star | sine | spiral | average |
|---|---|---|---|---|---|
| Lab 8, MuJoCo | 0.22 | 0.53 | 0.32 | 0.12 | 0.30 |
| Pure pursuit, MuJoCo | 0.15 | 4.76 | 0.61 | 0.19 | 1.43 |
| RL + Lab 8, MuJoCo | 0.02 | 0.24 | 0.02 | 0.01 | 0.07 |
| RL + pure pursuit, MuJoCo | 0.02 | 2.10 | 0.04 | 0.02 | 0.55 |
| Pure RL, MuJoCo | 0.04 | 0.18 | 0.05 | 0.04 | 0.08 |
| **Lab 8, Gazebo** | 0.49 | 0.79 | 0.62 | 0.23 | 0.54 |
| **Pure pursuit, Gazebo** | 0.35 | 2.38 | 0.69 | 0.27 | 0.92 |
| **RL + Lab 8, Gazebo** | 0.56 | 0.48 | 0.59 | 0.60 | 0.56 |
| **RL + pure pursuit, Gazebo** | 0.22 | 1.40 | 0.22 | 0.23 | 0.52 |
| **Pure RL, Gazebo** | 1.81 | 1.88 | 1.75 | 1.86 | 1.82 |

What to expect:
- Pure RL is very accurate in MuJoCo but ~3x worse than Lab 8 in Gazebo: it learned
  MuJoCo's motor response and has almost no tolerance for delay. In Gazebo it drives at
  its v/w limit most of the time (a visible wobble). It finished every run safely.
- The residual policies (`rl_lab8`, `rl_pp`) can only nudge their base controller, so
  they should never be much worse than it. In Gazebo both landed at Lab 8's level;
  `rl_pp` was the best on `eight`, `sine` and `spiral`, `rl_lab8` the best on `star`.
- Pure pursuit is the least accurate on `star` (sharp corners) but barely changes with delay.
- Gazebo is kinder than the real robot in one way: it does not limit the wheel speed, so
  `pp` and `rl_pp` on `star` may do worse on the robot than in Gazebo. The real robot also
  has WiFi delay between the lab PC and the robot, which Gazebo does not.

(Full tables: `results/controllers_compare.md` (simulation, with delay),
`results/controllers_gazebo.md` (Gazebo), `results/benchmark_lab8_summary.md`.)

Real-robot errors will be larger (odometry, wheel slip, delays); the question is
which controller loses more. Repeat a run if something went wrong (bumped, ran out
of floor); a bad run can be deleted from `runs/real/` (its `.csv`, `.json` and `.gif`).

### Live view and GIF by hand

The loop above does this for you. To run it by hand, start the viewer in a second
terminal (same Distrobox setup and `ROS_DOMAIN_ID`) **before** each `track` run:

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
git commit -m "Real robot runs: Lab 8, pure pursuit, RL (pure and residual)"
git push origin UevenTerrain
```

On the laptop: `git checkout UevenTerrain && git pull`, then
`cd sim && source ../.venv-sim/bin/activate && python compare_ros_runs.py ../runs/real`
prints each real-robot error next to the same run in MuJoCo and on the ideal model,
for all five controllers.

## 6. Uneven terrain

The same runs over the 3D-printed course, with the controllers that read the IMU.
The robot always starts on flat floor next to the course.

**Set up the course.**
1. Print the tiles from `runs/terrain/course2/` (on the laptop: `python -m tb3sim.terrain
   export-tiles course2`): 100 tiles of 250 mm, up to 97 mm tall. Print them as hollow shells.
2. Lay the tiles out as in `layout.png`. Fix them to the floor so they cannot slide.
3. `README.txt` in the same folder gives each trajectory's start pose in the course frame
   (origin = the course's lower-left corner, x along the columns). Mark these on the floor.
   The path is placed wherever the robot stands, so the start pose is what puts it over
   the bumps.

**Before the first run: measure the tip angle.** Put the robot on a board facing down the slope
and raise the board slowly until the rear caster lifts. It should happen at about 17-18 deg.
If it lifts much earlier, the battery or other parts have moved the center of mass forward,
and the 15 deg course is not safe. Tell the laptop side, because `COM_X` in `tip_guard.py` and the
simulation must be updated.

**Check the IMU.**

```bash
ros2 topic echo /imu --once        # orientation must change when you tilt the robot
```

**Run.** Same loop as in step 4, with the terrain controllers and a separate log folder:

```bash
cd ~/tb3_project
for traj in sine eight spiral star; do
  for ctrl in lab8 lab8_tuned lab8_imu pp pp_tuned pp_imu; do
    read -p "Put the robot at the course start for $traj / $ctrl, then press Enter "
    ros2 run tb3_tracking track --ros-args -p trajectory:=$traj -p controller:=$ctrl \
        -p log_dir:=~/tb3_project/runs/real_terrain
  done
done
```

Terrain RL policies (once trained and in `policies/`), e.g.
`-p controller:=rl_pp -p policy:=$HOME/tb3_project/policies/rl_pp_terrain_imu.npz`.
`lab8_tuned` / `lab8_imu` / `pp_tuned` / `pp_imu` read `policies/tuned_gains.json`. If it
is missing they warn and use the defaults (no IMU feed-forward; the `_imu` ones keep the tip
guard). Every run logs `tip_margin_mm`: how close the IMU tilt alone puts the robot to tipping.
The node warns once if it drops below 5 mm. Stand by to catch the robot on the steep downhills
with the controllers that have no guard (`lab8`, `pp`, `*_tuned`, `rl*`).

**AR-tag ground truth (optional, `pose_source:=artag`).** Use it when odometry is
suspect on the bumps.
1. Print tags: `ros2 run tb3_tracking tag_tools sheet --size 0.15` (PNGs + a YAML template
   in `runs/tags/`). Print them at exactly 15 cm and glue them flat onto boards.
2. Put the boards around the course with the tags at camera height. Measure each tag
   center and facing direction in the course frame, and write them into a copy of
   `ros2_ws/src/tb3_tracking/config/arena_tags.yaml`.
3. Calibrate the camera once (`ros2 run camera_calibration cameracalibrator ...`) so it
   publishes `camera_info`.
4. Check coverage: `ros2 run tb3_tracking tag_tools check --ros-args -p tag_map:=<your yaml>`.
   Drive the robot by hand along the course; it should report a pose (2+ tags is best)
   nearly everywhere.
5. Add to every `track` run:
   `-p pose_source:=artag -p tag_map:=<your yaml> -p cam_xyz:="[x, y, z]"`
   (the camera position on the robot in m, from the robot center on the floor; e.g. top
   mount `[-0.032, 0.0, 0.20]`). Topic parameters: `image_topic` (compressed) and
   `camera_info_topic`.

The node waits for the first tag fix before it starts. The log has the odometry pose, the
raw tag pose and the number of tags seen next to the fused pose, and the summary reports
the odometry drift.

Push the logs as in step 5 (`git add -f runs/real_terrain`).

## If something goes wrong

| Problem | Fix |
|---|---|
| Node says "Waiting for odometry..." forever | Bringup not running, wrong `ROS_DOMAIN_ID`, or namespaced topics (see step 2) |
| `controller must be one of ...` | Old code: you are not on `UevenTerrain` or did not rebuild (step 1) |
| `policies/rl_*.npz not found` | `git pull` again; or pass `-p policy:=/path/to/rl_lab8.npz` |
| `... is a 'lab8' policy, controller rl_pp needs 'pp'` | Wrong `-p policy:=` file for that controller; leave `policy` unset to use the default |
| `policy was trained with residual bounds / base gains ...` | `rl_policy.py` / `pure_pursuit.py` were changed after training; `git checkout` them or retrain |
| Live view: stuck at `Waiting for the track node...` | `track` not started, or the terminals have different `ROS_DOMAIN_ID` / sourcing |
| Robot drives off / oscillates | Ctrl+C; note which trajectory and controller; the log is still written |
| Robot doesn't move but node runs | Check `ros2 topic echo /cmd_vel` while running; check the robot battery |
| `no /imu message yet: running as if on flat ground` | Bringup does not publish `/imu`, or it is namespaced: `-p imu_topic:=/tb3_1/imu` |
| `no tuned gains for ...` | `policies/tuned_gains.json` missing: pull, or run `tune_gains.py --publish` on the laptop |
| `pose_source` artag waits forever | No tag in view, no `camera_info` (calibrate), or the wrong `image_topic`; try `tag_tools check` |
