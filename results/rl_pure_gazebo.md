# Pure RL vs Lab 8 across simulators (sim-to-sim check)

Error of the point 0.10 m ahead of the robot, RMS in cm. Gazebo = the real ROS node
(`ros2 run tb3_tracking track`, `controller:=lab8` / `rl`) on the Gazebo Burger; MuJoCo and
the ideal unicycle are the same trajectories and controllers in `compare_ros_runs.py`.
Policy: `policies/rl_pure.npz` (PPO, 50M steps, trained on MJX only, no domain randomization).

| controller | simulator | eight | star | sine | spiral |
|---|---|---|---|---|---|
| Lab 8 | MuJoCo (MJX) | 0.22 | 0.53 | 0.32 | 0.12 |
| Lab 8 | Gazebo (ROS node) | 0.51 | 0.75 | 0.65 | 0.32 |
| Lab 8 | ideal unicycle | 0.09 | 0.33 | 0.15 | 0.03 |
| pure RL | MuJoCo (MJX) | 0.04 | 0.18 | 0.05 | 0.04 |
| pure RL | Gazebo (ROS node) | 1.76 | 2.04 | 1.82 | 1.70 |
| pure RL | ideal unicycle | 0.26 | 0.22 | 0.26 | 0.25 |

Takeaway: in the simulator it was trained on, pure RL is ~4x more accurate than Lab 8,
but it learned MuJoCo's specific motor response. In another simulator it is ~3x worse
than Lab 8, and even on the ideal model it is worse. Lab 8's feedback law is
model-agnostic and degrades much less. Expect the real robot to look more like the
Gazebo rows than the MuJoCo rows. Next step: domain randomization (motor response,
delay, friction, mass) during training, as RLPP does for tire friction.

**Update:** reproduced with all five controllers in `controllers_gazebo.md` (Lab 8 0.54 cm,
pure RL 1.82 cm on average). The residual policies trained like RLPP, a bounded correction
on Lab 8 or on pure pursuit, do not fail in Gazebo: 0.56 and 0.52 cm. They do not yet keep
their MuJoCo gains either; domain randomization is still the next step.
