"""Follow a reference trajectory with the TurtleBot (Gazebo or real robot).

    ros2 run tb3_tracking track --ros-args -p trajectory:=eight -p controller:=lab8

Reads the pose from /odom, runs the controller at 20 Hz, publishes /cmd_vel.
The trajectory is placed at the robot's pose when the node starts, so no
odom reset is needed between runs. When it is done (or on Ctrl+C) the robot
is stopped and a log is written to <log_dir>/<run_name>.csv plus a .json
summary with the same metrics as the simulation benchmark.

Parameters
    trajectory      name in ~/tb3_project/trajectories (eight, star, sine, spiral; also star_round,
                    star_full, and the slower sine_slow, spiral_slow, star_slow, star_round_slow)
                    or a .npz path
    controller      lab8        class Lab 8 code: offset point tracks the path (path
                                starts at the offset point, like turtlebot_control.py)
                    lab8_shift  center-tracking variant: robot center tracks the path
                    pp          pure pursuit: keeps the same point as lab8 on the path by
                                following the matching center path (pure_pursuit.py)
                    lab8_tuned  lab8 with gains tuned by Optuna (sim/tune_classical.py) on the
                                same data and score as the v3 RL policies: k1 = gain on the error
                                along the heading (8.57), k2 = across it (8.38)
                    pp_tuned    pp with tuned numbers: pp_tau 0.317 s, pp_kv 12.7 /s, pp_ld_min 0.020 m
                    rl        pure-RL policy (a neural network, no Lab 8 inside) trained in
                                MuJoCo; keeps the same point as lab8 (0.10 m ahead) on the path
                    rl_lab8     Lab 8 + a bounded RL correction (RLPP-style residual)
                    rl_pp       pure pursuit + a bounded RL correction (RLPP-style residual)
                    rl_lab8_v3, rl_pp_v4, ...   other versions in ~/tb3_project/policies
                                (rl_<base>_vN.npz); same as rl_lab8 / rl_pp with that file
    k1, k2, offset_l, w_max     controller gains / offset (m) / angular clip (rad/s); for the rl*
                                controllers they are fixed by the policy (k = 1, 0.10 m, 2.0 rad/s)
                                (lab8_tuned: k1, k2 default to the tuned gains; set them to override)
    pp_tau, pp_kv, pp_ld_min    pure pursuit lookahead time (s), speed gain (1/s) and lookahead
                                floor (m); fixed by the policy for rl_pp, tuned values for pp_tuned
    preview         lab8_tuned only: aim at the reference this many s ahead (tuned: 0.001, about 0)
    policy          rl* policy file (default ~/tb3_project/policies/rl_pure.npz, rl_lab8.npz, rl_pp.npz,
                    rl_lab8_v3.npz, ...: the controller's own file)
    settle_time     extra seconds allowed after the reference ends
    goal_tol        stop early once the tracked point is this close to the goal (m)
    log_dir, run_name           where the log goes (run_name defaults to trajectory_controller_time)

For live viewing (ros2 run tb3_tracking live_plot) it also publishes
    /tracking/reference_path  nav_msgs/Path, once at the start (latched): the ideal path in odom
    /tracking/state           std_msgs/Float64MultiArray every tick:
                              [t, x, y, theta, tracked_x, tracked_y, ref_x, ref_y]
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Float64MultiArray

from tb3_tracking import pure_pursuit, rl_policy
from tb3_tracking.controllers import LAB8_TUNED, PP_TUNED, lab8_point_offset, lab8_tuned
from tb3_tracking.reference import DEFAULT_DIR, Reference, find_trajectory

CONTROL_PERIOD = 0.05
POLICY_DIR = DEFAULT_DIR.parent / "policies"
CLASSICAL = ("lab8", "lab8_shift", "pp", "lab8_tuned", "pp_tuned")
CONTROLLERS = CLASSICAL + rl_policy.rl_controllers(POLICY_DIR)     # rl* names: see rl_policy.policy_file


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Tracker(Node):
    def __init__(self):
        super().__init__("tb3_tracker")
        p = self.declare_parameter
        self.traj_name = p("trajectory", "eight").value
        self.controller = p("controller", "lab8").value
        lt = self.controller == "lab8_tuned"
        pt = self.controller == "pp_tuned"
        self.k1 = float(p("k1", LAB8_TUNED["k_fwd"] if lt else 1.0).value)
        self.k2 = float(p("k2", LAB8_TUNED["k_side"] if lt else 1.0).value)
        self.preview = float(p("preview", LAB8_TUNED["preview"]).value) if lt else None
        self.l = float(p("offset_l", 0.10).value)
        self.w_max = float(p("w_max", 2.0).value)
        self.settle = float(p("settle_time", 3.0).value)
        self.goal_tol = float(p("goal_tol", 0.05).value)
        self.pp_tau = float(p("pp_tau", PP_TUNED["tau"] if pt else pure_pursuit.TAU).value)
        self.pp_kv = float(p("pp_kv", PP_TUNED["kv"] if pt else pure_pursuit.KV).value)
        self.pp_ld_min = float(p("pp_ld_min", PP_TUNED["ld_min"] if pt else pure_pursuit.LD_MIN).value)
        traj_dir = p("trajectory_dir", "").value
        log_dir = p("log_dir", "~/tb3_project/runs/ros").value
        run_name = p("run_name", "").value
        rl_file = rl_policy.policy_file(self.controller)
        if self.controller not in CLASSICAL and rl_file is None:
            raise ValueError(f"controller must be one of {CONTROLLERS}")
        default_policy = POLICY_DIR / (rl_file or "rl_pure.npz")
        policy_path = Path(p("policy", str(default_policy)).value).expanduser()
        self.policy = None
        self.base = {"lab8": "lab8", "lab8_shift": "lab8", "pp": "pp",
                     "lab8_tuned": "lab8_tuned", "pp_tuned": "pp"}.get(self.controller)
        if rl_file is not None:
            if not policy_path.exists():
                raise FileNotFoundError(f"{policy_path} not found; rl* controllers here: "
                                        f"{', '.join(rl_policy.rl_controllers(POLICY_DIR))}")
            self.policy = rl_policy.Policy(policy_path)
            need = rl_policy.controller_base(self.controller)
            if self.policy.base != need:
                raise ValueError(f"{policy_path} is a '{self.policy.base}' policy, "
                                 f"controller {self.controller} needs '{need}'")
            self.base = None if self.policy.base == "none" else self.policy.base
            self.l, self.w_max = rl_policy.L_POINT, rl_policy.W_MAX         # fixed by training
            self.k1 = self.k2 = rl_policy.LAB8_K if self.base == "lab8" else None
            self.pp_tau, self.pp_kv = rl_policy.PP_TAU, rl_policy.PP_KV
            self.pp_ld_min = pure_pursuit.LD_MIN
            self.get_logger().info(f"RL policy ({self.policy.base} base): {policy_path}")
        if self.base != "pp":
            self.pp_tau = self.pp_kv = self.pp_ld_min = None
        self.policy_path = str(policy_path) if self.policy else None

        self.ref = Reference(find_trajectory(self.traj_name, traj_dir),
                             center_l=self.l if self.base == "pp" else None)
        stem = Path(self.traj_name).stem
        self.run_name = run_name or f"{stem}_{self.controller}_{time.strftime('%Y%m%d-%H%M%S')}"
        self.log_dir = Path(log_dir).expanduser()

        self.pub = self.create_publisher(Twist, p("cmd_topic", "/cmd_vel").value, 10)
        self.create_subscription(Odometry, p("odom_topic", "/odom").value, self.on_odom, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.path_pub = self.create_publisher(PathMsg, "/tracking/reference_path", latched)
        self.state_pub = self.create_publisher(Float64MultiArray, "/tracking/state", 10)
        self.timer = self.create_timer(CONTROL_PERIOD, self.loop)
        self.pose = None
        self.t0 = None
        self.rows = []
        self.done = False
        self.get_logger().info(
            f"{stem} ({self.ref.family}, {self.ref.duration:.1f} s), controller={self.controller}, "
            f"k=[{self.k1}, {self.k2}], preview={self.preview}, "
            f"pp=[tau {self.pp_tau}, kv {self.pp_kv}, ld_min {self.pp_ld_min}], l={self.l}, "
            f"w_max={self.w_max}. Waiting for odometry...")

    def on_odom(self, msg):
        pp, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.pose = (pp.x, pp.y, yaw_of(q))

    def loop(self):
        if self.done or self.pose is None:
            return
        now = self.get_clock().now()
        if now.nanoseconds == 0:            # sim time not running yet
            return
        x, y, th = self.pose
        if self.t0 is None:
            if self.controller != "lab8_shift":     # path starts at the offset point (class code)
                origin = (x + self.l * math.cos(th), y + self.l * math.sin(th), th)
            else:                           # path starts at the robot center
                origin = (x, y, th)
            self.ref.set_origin(origin)
            self.t0 = now
            self.publish_path(now)
            self.get_logger().info("Started.")
        t = (now - self.t0).nanoseconds * 1e-9
        r, finished = self.ref.sample(t)
        base = None
        if self.base == "lab8":
            base = lab8_point_offset((x, y, th), r, self.k1, self.k2, self.l,
                                     shift_ref=(self.controller == "lab8_shift"), w_max=self.w_max)
        elif self.base == "lab8_tuned":      # k1 / k2: along / across the heading
            base = lab8_tuned((x, y, th), self.ref.sample(t + self.preview)[0], self.k1, self.k2,
                              self.l, w_max=self.w_max)
        elif self.base == "pp":              # carrot: the center reference pp_tau s ahead
            base = pure_pursuit.pure_pursuit((x, y, th), self.ref.sample(t, center=True)[0],
                                             self.ref.sample(t + self.pp_tau, center=True)[0],
                                             self.pp_kv, w_max=self.w_max, ld_min=self.pp_ld_min)
        if self.policy is not None:          # the policy also sees the reference up to 1 s ahead
            rows = [self.ref.sample(t + k * CONTROL_PERIOD)[0] for k in rl_policy.LOOKAHEAD]
            v, w = self.policy((x, y, th), rows, base)
        else:
            v, w = base
        v, w = float(v), float(w)
        ax, ay = x + self.l * math.cos(th), y + self.l * math.sin(th)
        tracked = (x, y) if self.controller == "lab8_shift" else (ax, ay)
        err = math.hypot(tracked[0] - r[0], tracked[1] - r[1])
        self.state_pub.publish(Float64MultiArray(data=[t, x, y, th, tracked[0], tracked[1], r[0], r[1]]))
        if finished and (err < self.goal_tol or t > self.ref.duration + self.settle):
            self.finish("goal reached" if err < self.goal_tol else "settle time over")
            return
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = float(v), float(w)
        self.pub.publish(cmd)
        self.rows.append((t, x, y, th, *r, v, w))

    def publish_path(self, stamp):
        msg = PathMsg()
        msg.header.frame_id = "odom"
        msg.header.stamp = stamp.to_msg()
        for row in np.vstack([self.ref.world[::2], self.ref.world[-1:]]):   # every 0.1 s + the goal
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = float(row[0]), float(row[1])
            ps.pose.orientation.z, ps.pose.orientation.w = math.sin(row[4] / 2), math.cos(row[4] / 2)
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    def stop_robot(self):
        for _ in range(3):
            self.pub.publish(Twist())

    def finish(self, reason):
        self.done = True
        self.stop_robot()
        if not self.rows:
            return
        a = np.array(self.rows)
        t, x, y, th, xd, yd = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5]
        active = t <= self.ref.duration
        center = np.hypot(x - xd, y - yd)
        point = np.hypot(x + self.l * np.cos(th) - xd, y + self.l * np.sin(th) - yd)
        summary = dict(
            trajectory=self.traj_name, family=self.ref.family, controller=self.controller,
            k1=self.k1, k2=self.k2, preview=self.preview, offset_l=self.l, w_max=self.w_max,
            pp_tau=self.pp_tau, pp_kv=self.pp_kv, pp_ld_min=self.pp_ld_min,
            policy=self.policy_path, end_reason=reason,
            ref_duration_s=self.ref.duration, run_duration_s=float(t[-1]),
            center_rms_err_cm=float(np.sqrt(np.mean(center[active] ** 2)) * 100),
            center_max_err_cm=float(center[active].max() * 100),
            center_final_err_cm=float(center[-1] * 100),
            offset_point_rms_err_cm=float(np.sqrt(np.mean(point[active] ** 2)) * 100),
            saturated_pct=float(np.mean((np.abs(a[:, 10]) >= 0.2199) | (np.abs(a[:, 11]) >= self.w_max - 1e-4)) * 100),
        )
        self.log_dir.mkdir(parents=True, exist_ok=True)
        header = "t,x,y,theta,x_d,y_d,xdot_d,ydot_d,theta_d,thetadot_d,v_cmd,w_cmd"
        np.savetxt(self.log_dir / f"{self.run_name}.csv", a, delimiter=",", header=header, comments="", fmt="%.5f")
        (self.log_dir / f"{self.run_name}.json").write_text(json.dumps(summary, indent=1))
        self.get_logger().info(
            f"Done ({reason}). Center RMS {summary['center_rms_err_cm']:.2f} cm, max "
            f"{summary['center_max_err_cm']:.2f} cm, offset-point RMS {summary['offset_point_rms_err_cm']:.2f} cm. "
            f"Log: {self.log_dir / self.run_name}.csv")


def main(args=None):
    rclpy.init(args=args)
    node = Tracker()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):    # Ctrl+C or kill/timeout
        pass
    finally:
        if not node.done:
            try:
                node.finish("interrupted")
            except Exception:  # context may already be shut down by Ctrl+C
                pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
