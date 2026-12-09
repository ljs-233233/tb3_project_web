# Lab guide: Lab 8, pure pursuit and RL on the real TurtleBot

Runs the controllers on the four shared trajectories on the real Burger and logs
every run (plus a GIF of it), so the results can be compared with the simulation
on the laptop. Assumes the lab PC is set up as in the Lab PC Setup Guide
(Distrobox, ROS 2 Humble, `~/tb3_project` cloned).

All of them keep the same point, 0.10 m in front of the robot center, on the path, with
the same limits (0.22 m/s, 2.0 rad/s). The RL ones need only NumPy; nothing to install.

| Controller | What it is |
|---|---|
| `lab8` | Class Lab 8 point-offset controller (k1 = k2 = 1, l = 0.10 m) |
| `pp` | Pure pursuit: steers along the arc to a point on the path 0.4 s ahead (kv = 4 keeps it on schedule). It follows the center path that keeps the 0.10 m point on the reference, and can back up at sharp corners |
| `rl_lab8` | Lab 8 + a bounded RL correction (`policies/rl_lab8.npz`, \|dv\| <= 0.05 m/s, \|dw\| <= 0.5 rad/s): never far from Lab 8. Hand-set training settings, the 2000 new paths |
| `rl_pp` | Pure pursuit + the same bounded RL correction (`policies/rl_pp.npz`, the RLPP recipe), hand-set like `rl_lab8` |
| `rl_lab8_op`, `rl_pp_op` | The main flat-floor RL policies: trained on more paths, each with its own correction bounds (`policies/rl_lab8_op.npz`, `rl_pp_op.npz`; were called `_v3`) |
| `rl_lab8_smo`, `rl_pp_smo` | The same, trained on late position data like odometry over WiFi (were called `_v4`) |

The controller name is the policy file name: `policies/rl_lab8_<tag>.npz` is controller
`rl_lab8_<tag>`, so a new policy works with no code change (copy the file into `policies/`
and pass its name). The old names `rl_lab8_v3`, `rl_pp_v4`, ... still work. Pure RL
(`rl`, `policies/rl_pure.npz`) is still there but is not part of the comparison.

## 1. Get the latest code (lab PC, inside Distrobox)

This work is on the `terrain` branch (`real-time-tracking` + Dylan's `UevenTerrain`):

```bash
cd ~/tb3_project && git fetch && git checkout terrain && git pull
source /opt/ros/humble/setup.bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
ls ~/tb3_project/policies/                    # rl_lab8_op.npz, rl_pp_op.npz, ... must be there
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
| `star` | 42 s | 0.1 m | 1.3 m | 0.9 m | 0 m |
| `star_round` | 38 s | 0.1 m | 1.3 m | 1.0 m | 0 m |
| `star_full` | 75 s | 0.2 m | 2.5 m | 1.8 m | 0 m |

`star` is now **half size** (1.4 m x 0.9 m; same shape, tighter corners) so it fits the lab
floor. `star_round` is the same half-size star with 10 cm round corners (every corner is a
circular arc, so the robot never has to nearly turn in place). `star_full` is the original
2.7 m x 1.8 m star, kept as a file only. Keep the full margin for `pp` on `star`: it cuts the
sharp corners by up to ~11 cm in simulation (~3 cm on `star_round`).

The slow copies `sine_slow` (28 s), `spiral_slow` (43 s), `star_slow` (62 s) and
`star_round_slow` (56 s) need the same space as their normal versions: same shape, driven
slower (see "Slow paths" below).

## 4. Run

Put the robot at the start, facing the open space. The node waits for odometry,
drives the path, stops the robot and writes the log. **Ctrl+C stops the robot at
any time** (it sends zero velocity). Run the shortest trajectories first, and do each
trajectory with every controller from the same starting spot.

The loop below does all 16 runs (4 trajectories x 4 controllers, ~8 min of driving),
pausing before each one so you can put the robot back. For each run it also starts
the live view in the background, which shows the robot over the ideal path and saves
`runs/real/<trajectory>_<controller>.gif` when the run ends.

```bash
cd ~/tb3_project
for traj in sine eight spiral star; do
  for ctrl in lab8 pp rl_lab8_op rl_pp_op; do
    read -p "Put the robot at the start for $traj / $ctrl, then press Enter "
    ros2 run tb3_tracking live_plot --ros-args -p out:=$HOME/tb3_project/runs/real/${traj}_${ctrl}.gif &
    sleep 2                                          # let the viewer subscribe first
    ros2 run tb3_tracking track --ros-args -p trajectory:=$traj -p controller:=$ctrl -p log_dir:=~/tb3_project/runs/real
    echo "Writing the GIF..."; wait                  # live_plot exits once the GIF is saved
  done
done
```

Writing a GIF takes about as long as the run (about 40 s for `star`); reposition the
robot meanwhile. Without a display (ssh), add `-p show:=false` to the `live_plot` line:
it still records the GIF. To skip GIFs, delete the `live_plot`, `sleep` and `wait` lines.
Ctrl+C during a run stops the robot; press it again to leave the loop.

Or one run at a time, e.g.
`ros2 run tb3_tracking track --ros-args -p trajectory:=sine -p controller:=rl_lab8_op -p log_dir:=~/tb3_project/runs/real`.

To compare the policy versions, put them in the `for ctrl in ...` list, e.g.
`for ctrl in rl_lab8 rl_lab8_op rl_lab8_smo rl_pp rl_pp_op rl_pp_smo; do`, or run one:
`ros2 run tb3_tracking track --ros-args -p trajectory:=sine -p controller:=rl_lab8_op -p log_dir:=~/tb3_project/runs/real`.

### The `_smo` policies and the round star

`rl_lab8_smo` and `rl_pp_smo` were trained on late position data (the pose up to 100 ms
old, sometimes not updated), like a real robot's odometry over WiFi. In Gazebo they
removed the zigzag of the `_op` policies (see "What to expect"). Try `rl_lab8_smo` first: `rl_pp_smo` is
closer to the edge of zigzagging. To run them, with the base controllers for comparison,
on every path including `star_round` (20 runs, ~11 min of driving):

```bash
cd ~/tb3_project
for traj in sine eight spiral star star_round; do
  for ctrl in lab8 pp rl_lab8_smo rl_pp_smo; do
    read -p "Put the robot at the start for $traj / $ctrl, then press Enter "
    ros2 run tb3_tracking live_plot --ros-args -p out:=$HOME/tb3_project/runs/real/${traj}_${ctrl}.gif &
    sleep 2
    ros2 run tb3_tracking track --ros-args -p trajectory:=$traj -p controller:=$ctrl -p log_dir:=~/tb3_project/runs/real
    echo "Writing the GIF..."; wait
  done
done
```

Or just the round star with `_smo` RL + Lab 8:
`ros2 run tb3_tracking track --ros-args -p trajectory:=star_round -p controller:=rl_lab8_smo -p log_dir:=~/tb3_project/runs/real`.
Watch the `_smo` runs for a side-to-side wobble (zigzag) and Ctrl+C if it grows.

### Slow paths (fit the real wheel speed)

On the real Burger the wheels top out near **0.19 m/s** (measured from odometry in
`runs/real`), but keeping the tracked point on the normal paths needs up to 0.25 m/s
(`spiral` 0.19, `eight` 0.21, `sine` 0.22, `star` / `star_round` 0.25). When a wheel is
short, the robot turns less than commanded and cuts the curve, whichever controller is
driving. The `*_slow` paths are the same shapes driven slower so that no wheel ever needs
more than 0.17 m/s (0.02 m/s left for corrections). `python -m tb3sim.trajectories list`
prints the fastest wheel each path needs.

On these paths the controllers are compared fairly: in a simulation of the real robot
(0.19 m/s wheels, 0.18 s wheel lag fitted to the odometry), Lab 8's error drops 5-13x and
what is left is mostly wheel lag, which RL can predict. Expected RMS cm, Lab 8 /
`rl_lab8_smo`: `spiral_slow` 0.30 / 0.28, `sine_slow` 1.07 / 0.69,
`star_round_slow` 0.85 / 0.59, `star_slow` 1.58 / 1.01. These differences are
small, so run each controller **3 times** and compare the averages (single runs on the
real robot differed by 1-2 cm). 48 runs, ~40 min of driving:

```bash
cd ~/tb3_project
for traj in sine_slow spiral_slow star_round_slow star_slow; do
  for rep in 1 2 3; do
    for ctrl in lab8 rl_lab8_smo pp rl_pp_smo; do
      read -p "Put the robot at the start for $traj / $ctrl (run $rep), then press Enter "
      ros2 run tb3_tracking live_plot --ros-args -p out:=$HOME/tb3_project/runs/real/${traj}_${ctrl}_${rep}.gif &
      sleep 2
      ros2 run tb3_tracking track --ros-args -p trajectory:=$traj -p controller:=$ctrl -p log_dir:=~/tb3_project/runs/real
      echo "Writing the GIF..."; wait
    done
  done
done
```

Each run's CSV/JSON gets a time stamp, so repeats never overwrite each other. To save
time, drop the `live_plot`, `sleep` and `wait` lines (no GIFs), or do `rep` 1 first.

### Tuned Lab 8 and pure pursuit (the fair comparison)

The RL policies had millions of training steps, while Lab 8 and pure pursuit used
hand-picked numbers. `lab8_tuned` and `pp_tuned` are the same two controllers with their
numbers tuned by Optuna on the **same data and score that picked the `_op` policies (`rl_*_op`)**
(`sim/tune_classical.py`, results in `results/classical_vs_rl.md`):

- `lab8_tuned`: Lab 8 with gain 8.57 on the error along the robot's heading and 8.38
  across it (Lab 8 uses 1 for both). Set `-p k1:=... -p k2:=...` to try other gains.
- `pp_tuned`: pure pursuit with lookahead 0.317 s, speed gain 12.7 /s and lookahead floor
  0.020 m (`-p pp_tau:=`, `-p pp_kv:=`, `-p pp_ld_min:=` to override).

Use the **slow paths** only. On the full-speed `star` the wheels run out of speed and the
high gains make tuned Lab 8 much worse (15.8 cm RMS in the simulation of the real robot,
against 8.5 cm for Lab 8). Expected RMS cm in that simulation (0.19 m/s wheels, 0.18 s
wheel lag):

| | sine_slow | spiral_slow | star_slow | star_round_slow | average |
|---|---|---|---|---|---|
| `lab8` | 1.07 | 0.30 | 1.58 | 0.85 | 0.95 |
| `lab8_tuned` | 0.25 | 0.15 | 0.39 | 0.29 | 0.27 |
| `rl_lab8_op` | 0.34 | 0.35 | 0.41 | 0.38 | 0.37 |
| `pp` | 1.27 | 0.43 | 2.73 | 1.14 | 1.39 |
| `pp_tuned` | 0.86 | 0.65 | 2.81 | 1.43 | 1.44 |
| `rl_pp` | 0.31 | 0.26 | 1.16 | 0.39 | 0.53 |

So on the real robot we expect tuned Lab 8 to match or beat the best RL policy, and tuned
pure pursuit not to improve much (it has no feedforward, which tuning cannot add). The
differences are a few millimetres, so again run each controller **3 times**. 72 runs,
~60 min of driving:

```bash
cd ~/tb3_project
for traj in sine_slow spiral_slow star_round_slow star_slow; do
  for rep in 1 2 3; do
    for ctrl in lab8 lab8_tuned rl_lab8_op pp pp_tuned rl_pp; do
      read -p "Put the robot at the start for $traj / $ctrl (run $rep), then press Enter "
      ros2 run tb3_tracking live_plot --ros-args -p out:=$HOME/tb3_project/runs/real/${traj}_${ctrl}_${rep}.gif &
      sleep 2
      ros2 run tb3_tracking track --ros-args -p trajectory:=$traj -p controller:=$ctrl -p log_dir:=~/tb3_project/runs/real
      echo "Writing the GIF..."; wait
    done
  done
done
```

Watch `lab8_tuned` on its first run: its gains are 8x Lab 8's, so if the robot shakes
side to side, press Ctrl+C and note it (the simulation does not predict that, but
real odometry is noisier). `python compare_ros_runs.py ../runs/real` (in `sim/`) replays
every run, the tuned ones included, in MuJoCo and the kinematic model with the same numbers.

At the end each run prints its error, e.g.
`Done (goal reached). Center RMS ... offset-point RMS 0.85 cm. Log: ...`.
The offset-point RMS is the number to compare (it is what every controller aims to
keep on the path). For reference, RMS error in cm, in MuJoCo (where the RL policies
were trained) and in Gazebo (the same ROS 2 node, simulated Burger). The `star` column
is the **old full-size star** (now `star_full`); see below for the half-size and round stars.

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
- `_smo` policies (late-data training), Gazebo, same four paths (old full-size star), RMS cm average /
  turn-command jitter (mean change of w per 50 ms step; zigzag shows as 0.1-0.3):
  Lab 8 0.51 / 0.014, `rl_lab8_op` 0.20 / 0.072, **`rl_lab8_smo` 0.38 / 0.014**;
  pure pursuit 0.91 / 0.021, `rl_pp_op` 0.82 / 0.336, **`rl_pp_smo` 0.63 / 0.029**
  (`results/gazebo_v4.md`). The `_smo` policies keep the smooth steering of their base controller and
  is still more accurate than it.
- Half-size `star` / `star_round`, MuJoCo RMS cm: Lab 8 0.43 / 0.51, pure pursuit
  5.35 / 1.18, `rl_lab8_smo` 0.68 / 0.54, `rl_pp_smo` 3.24 / 0.58. Round corners mostly
  help pure pursuit, which cuts sharp corners. MuJoCo gives the controller a perfectly
  fresh pose, which the `_smo` policies were not tuned for (they expect late data), so they can trail Lab 8
  there; with late data (Gazebo, the real robot) it is the other way around.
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

On the laptop: `git checkout terrain && git pull`, then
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
  for ctrl in lab8 lab8_int_terrain lab8_imu_terrain pp pp_terrain pp_imu_terrain; do
    read -p "Put the robot at the course start for $traj / $ctrl, then press Enter "
    ros2 run tb3_tracking track --ros-args -p trajectory:=$traj -p controller:=$ctrl \
        -p log_dir:=~/tb3_project/runs/real_terrain
  done
done
```

Terrain RL policies (once trained and in `policies/`), e.g.
`-p controller:=rl_pp_terrain` (or `rl_lab8_terrain`).
`lab8_int_terrain` / `lab8_imu_terrain` / `pp_terrain` / `pp_imu_terrain` read `policies/tuned_gains.json`. If it
is missing they warn and use the defaults (no IMU feed-forward; the `_imu` ones keep the tip
guard). Every run logs `tip_margin_mm`: how close the IMU tilt alone puts the robot to tipping.
The node warns once if it drops below 5 mm. Stand by to catch the robot on the steep downhills
with the controllers that have no guard (`lab8`, `pp`, `*_tuned`, `lab8_int_terrain`, `pp_terrain`, `rl*`).

**AR-tag ground truth (optional, `pose_source:=artag`).** Use it when odometry is
suspect on the bumps.
1. Print tags: `ros2 run tb3_tracking tag_tools sheet --size 0.20` (PNGs + a YAML template
   in `runs/tags/`). Print them at exactly 20 cm (the lab camera is 640x480) and glue them flat onto boards.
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
