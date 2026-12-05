# Lab 8 vs pure pursuit vs RL in Gazebo (ROS 2)

Error of the point 0.10 m ahead of the robot vs the reference, RMS in cm. Gazebo = the real ROS 2 node
(`ros2 run tb3_tracking track`, `use_sim_time:=true`) on the Gazebo Classic 11 TurtleBot3 Burger
(`sim_world.launch.py`, headless), ROS 2 Humble. Every run reached the goal. Logs: `runs/gazebo/`
(`cd sim && python compare_ros_runs.py ../runs/gazebo` compares each with MuJoCo). Policies: `policies/rl_*.npz`,
all trained on MuJoCo only (no domain randomization).

| controller | eight | star | sine | spiral | average | MuJoCo average | at v/w limit % (worst) |
|---|---|---|---|---|---|---|---|
| Lab 8 (k=1) | 0.49 | 0.79 | 0.62 | 0.23 | 0.54 | 0.30 | 1 |
| pure pursuit (tau=0.4, kv=4) | 0.35 | 2.38 | 0.69 | 0.27 | 0.92 | 1.43 | 14 |
| RL + Lab 8 | 0.56 | **0.48** | 0.59 | 0.60 | 0.56 | 0.07 | 22 |
| RL + pure pursuit | **0.22** | 1.40 | **0.22** | **0.23** | 0.52 | 0.55 | 19 |
| pure RL | 1.81 | 1.88 | 1.75 | 1.86 | 1.82 | 0.08 | 74 |

Bold = best on that trajectory. Lab 8 and pure RL match the earlier Gazebo runs (`rl_pure_gazebo.md`):
Lab 8 0.54 vs 0.56 cm, pure RL 1.82 vs 1.83 cm.

## What it shows

- **Pure RL fails again** (1.8 cm on every shape, 22x worse than in MuJoCo). Its command sits at the v/w
  limit up to 74% of the time: the limit cycle from overfitting MuJoCo's motor response.
- **The residual policies do not fail**: RL + Lab 8 0.56 cm, RL + pure pursuit 0.52 cm, about Lab 8's 0.54.
  The bounded correction keeps them near their base controller. But their big MuJoCo advantage (0.07 / 0.55
  cm) mostly does not carry over, so they too learned some MuJoCo-specific behavior.
- **RL + pure pursuit is best on 3 of 4 trajectories** (0.22-0.23 cm on eight, sine, spiral, 2-3x better
  than Lab 8). On `star`, its weak spot, it improves pure pursuit 2.38 -> 1.40 cm but stays behind Lab 8.
- **RL + Lab 8 is best on `star`** (0.48 vs Lab 8 0.79) but worse than Lab 8 on `spiral` (0.60 vs 0.23).
- Gazebo's Burger does not cap wheel speed at 6.9 rad/s like MuJoCo and the real motors: pure pursuit on
  `star` (2.38 cm) matches the ideal model without the cap (2.47), not MuJoCo (4.76).

Next: domain randomization (command delay, motor response) in training, so the residuals keep their
MuJoCo gains in Gazebo and on the robot.
