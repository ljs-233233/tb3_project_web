"""Follow a reference trajectory with the TurtleBot (Gazebo or real robot).

    ros2 run tb3_tracking track --ros-args -p trajectory:=eight -p controller:=lab8

Reads the pose from /odom (or AR tags, see pose_source), the IMU from /imu, runs
the controller at 20 Hz, publishes /cmd_vel. The trajectory is placed at the
robot's pose when the node starts, so no odom reset is needed between runs. When
it is done (or on Ctrl+C) the robot is stopped and a log is written to
<log_dir>/<run_name>.csv plus a .json summary with the same metrics as the
simulation benchmark.

Parameters
    trajectory      name in ~/tb3_project/trajectories (eight, star, sine, spiral; also star_round,
                    star_full, and the slower sine_slow, spiral_slow, star_slow, star_round_slow)
                    or a .npz path
    controller      lab8        class Lab 8 code: offset point tracks the path (path
                                starts at the offset point, like turtlebot_control.py)
                    lab8_shift  center-tracking variant: robot center tracks the path
                    pp          pure pursuit: keeps the same point as lab8 on the path by
                                following the matching center path (pure_pursuit.py)
                    lab8_tuned  lab8 with gains tuned by Optuna (sim/tune_classical.py) on flat
                                floor, same data and score as rl_lab8_op: k1 = gain on the error
                                along the heading (8.57), k2 = across it (8.38)
                    pp_tuned    pp tuned the same way: pp_tau 0.317 s, pp_kv 12.7 /s, pp_ld_min 0.020 m
                Uneven terrain (tuned by sim/tune_gains.py, gains in gains_file):
                    lab8_int_terrain  Lab 8 + integral action (no IMU)
                    lab8_imu_terrain  Lab 8 + integral + IMU slope feedforward
                    pp_terrain        pure pursuit (tau, kv) (no IMU)
                    pp_imu_terrain    pure pursuit + IMU slope feedforward
                    (the *_imu_terrain ones also run the tip guard: tip_guard.py limits
                    braking downhill from the IMU tilt so the robot does not pitch
                    onto its nose; every run logs the IMU tipping margin, tip_margin_mm)
                RL (policy files in ~/tb3_project/policies, names explained in rl_policy.py):
                    rl_lab8_op, rl_pp_op        residual RL on Lab 8 / pure pursuit, flat floor
                    rl_lab8_smo, rl_pp_smo      the same, trained with late position data
                    rl_lab8, rl_pp              as _op, but hand-set training settings (no Optuna)
                    rl                          pure RL (a neural network, no controller inside)
                    rl_*_terrain*               terrain policies (observation version 2): they
                                                also read /imu and the odom twist
                    (old names rl_lab8_v3 / _v4, rl_pp_v3 / _v4 still work: = _op / _smo)
                    All keep the point 0.10 m ahead of the robot on the path, except lab8_shift.
    k1, k2, offset_l, w_max     controller gains / offset (m) / angular clip (rad/s); for the rl*
                                controllers they are fixed by the policy (k = 1, 0.10 m, 2.0 rad/s)
                                (lab8_tuned: k1, k2 default to the tuned gains; set them to override)
    pp_tau, pp_kv, pp_ld_min    pure pursuit lookahead time (s), speed gain (1/s) and lookahead
                                floor (m); fixed by the policy for rl_pp*, tuned values for pp_tuned
    preview         lab8_tuned only: aim at the reference this many s ahead (tuned: 0.001, about 0)
    gains_file      tuned gains for the *_terrain controllers (default
                    ~/tb3_project/policies/tuned_gains.json, from sim/tune_gains.py)
    policy          rl* policy file (default: the controller's own file in ~/tb3_project/policies)
    imu_topic       sensor_msgs/Imu (default /imu); its orientation gives the slope
    pose_source     odom   (default) wheel odometry
                    artag  odometry corrected by AR tags seen by the robot's camera (ground
                           truth when odometry drifts on uneven terrain). Needs:
                           tag_map (YAML, see config/arena_tags.yaml), image_topic
                           (CompressedImage), camera_info_topic, cam_xyz / cam_rpy (camera
                           mount on the robot, m / deg; default: the lab 4 mount), fuse_gain,
                           max_jump (m). robot_name (default $ROBOT_NAME): camera topics
                           /<robot>/image_raw/compressed and /<robot>/camera_info, as in lab 4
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
import os
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64MultiArray

from tb3_tracking import lab8_imu, pure_pursuit, rl_policy, tip_guard
from tb3_tracking.controllers import LAB8_TUNED, PP_TUNED, lab8_point_offset, lab8_tuned
from tb3_tracking.reference import DEFAULT_DIR, Reference, find_trajectory

CONTROL_PERIOD = 0.05
POLICY_DIR = DEFAULT_DIR.parent / "policies"
# terrain controllers (sim/tune_gains.py): name -> control module
TERRAIN = {"lab8_int_terrain": lab8_imu, "lab8_imu_terrain": lab8_imu,
           "pp_terrain": pure_pursuit, "pp_imu_terrain": pure_pursuit}
IMU_CONTROLLERS = ("lab8_imu_terrain", "pp_imu_terrain")
CLASSICAL = ("lab8", "lab8_shift", "pp", "lab8_tuned", "pp_tuned") + tuple(TERRAIN)
CONTROLLERS = CLASSICAL + rl_policy.rl_controllers(POLICY_DIR)     # rl* names: see rl_policy.policy_file
DEFAULT_GAINS = POLICY_DIR / "tuned_gains.json"


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def stamp(msg):
    return msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec


class Tracker(Node):
    def __init__(self):
        super().__init__("tb3_tracker")
        p = self.declare_parameter
        self.traj_name = p("trajectory", "eight").value
        self.controller = rl_policy.canonical(p("controller", "lab8").value)    # old rl_*_vN names too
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
        gains_path = Path(p("gains_file", str(DEFAULT_GAINS)).value).expanduser()
        self.pose_source = p("pose_source", "odom").value
        rl_file = rl_policy.policy_file(self.controller)
        if self.controller not in CLASSICAL and rl_file is None:
            raise ValueError(f"controller must be one of {CONTROLLERS}")
        if self.pose_source not in ("odom", "artag"):
            raise ValueError("pose_source must be odom or artag")
        default_policy = POLICY_DIR / (rl_file or "rl_pure.npz")
        policy_path = Path(p("policy", str(default_policy)).value).expanduser()
        self.policy = None
        self.params = None
        self.cstate = None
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
            self.get_logger().info(f"RL policy ({self.policy.base} base, observation version "
                                   f"{self.policy.version}): {policy_path}")
        elif self.controller in TERRAIN:
            mod = TERRAIN[self.controller]
            gains = json.loads(gains_path.read_text()) if gains_path.exists() else {}
            imu = self.controller in IMU_CONTROLLERS
            if self.controller in gains:
                self.params = np.array(mod.full_params(gains[self.controller]["params"], imu), float)
            else:
                self.params = np.array(mod.DEFAULT_IMU if imu else mod.DEFAULT, float)
                self.get_logger().warn(f"no tuned gains for {self.controller} in {gains_path}; using defaults "
                                       f"(no IMU feedforward{', tip guard on' if imu else ''})")
            self.l, self.w_max = mod.L, mod.W_MAX
            self.k1 = self.k2 = None
            self.cstate = mod.init_state()
            if mod is pure_pursuit:
                self.base = "pp"
                self.pp_tau, self.pp_kv = float(self.params[0]), float(self.params[1])
                self.pp_ld_min = pure_pursuit.LD_MIN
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
        # sensor-data QoS (best effort): receives the IMU whether the robot publishes it best
        # effort or reliable (a reliable subscriber gets nothing from a best-effort publisher)
        self.imu_topic = p("imu_topic", "/imu").value
        self.create_subscription(Imu, self.imu_topic, self.on_imu, qos_profile_sensor_data)
        self.odom = None
        self.vel = (0.0, 0.0)
        self.grav = np.array([0.0, 0.0, -1.0])
        self.imu_seen = False
        self.imu_n = 0
        self.imu_late_warned = False
        self.tip_warned = False
        self.fuser = self.loc = None
        self.last_fix = None
        if self.pose_source == "artag":
            self.setup_artag(p)
        self.timer = self.create_timer(CONTROL_PERIOD, self.loop)
        self.t0 = None
        self.rows = []
        self.done = False
        self.get_logger().info(
            f"{stem} ({self.ref.family}, {self.ref.duration:.1f} s), controller={self.controller}, "
            f"k=[{self.k1}, {self.k2}], preview={self.preview}, "
            f"pp=[tau {self.pp_tau}, kv {self.pp_kv}, ld_min {self.pp_ld_min}], l={self.l}, w_max={self.w_max}, "
            f"pose from {self.pose_source}. Waiting for "
            f"{'odometry and a first tag fix' if self.fuser else 'odometry'}...")

    # ------------------------------------------------------------ AR tags
    def setup_artag(self, p):
        from sensor_msgs.msg import CameraInfo, CompressedImage
        from tb3_tracking import artag
        from tb3_tracking.pose_fusion import PoseFuser
        self.artag = artag
        tag_map = p("tag_map", "").value
        if not tag_map:
            raise ValueError("pose_source:=artag needs -p tag_map:=<yaml> (see config/arena_tags.yaml)")
        self.tag_map = artag.load_tag_map(Path(tag_map).expanduser())
        self.T_base_cam = artag.camera_transform(list(p("cam_xyz", artag.LAB_CAM_XYZ).value),
                                                 list(p("cam_rpy", artag.LAB_CAM_RPY).value))
        self.fuser = PoseFuser(gain=float(p("fuse_gain", 0.15).value), max_jump=float(p("max_jump", 0.3).value))
        # lab robots publish the camera under their name (lab 4): /<robot>/image_raw, /<robot>/camera_info
        image, info = artag.camera_topics(p("robot_name", os.environ.get("ROBOT_NAME", "")).value)
        self.create_subscription(CameraInfo, p("camera_info_topic", info).value, self.on_info, 1)
        self.create_subscription(CompressedImage, p("image_topic", image).value, self.on_image, 1)

    def on_info(self, msg):
        if self.loc is None:
            self.loc = self.artag.TagLocalizer(self.tag_map, msg.k, msg.d, self.T_base_cam)
            self.get_logger().info(f"camera calibration received; {len(self.tag_map['tags'])} tags in the map")

    def on_image(self, msg):
        if self.loc is None:
            return
        import cv2
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_GRAYSCALE)
        g = self.grav                       # robot tilt from the IMU constrains the tag solution
        fix = self.loc.locate(img, roll=math.atan2(-g[1], -g[2]), pitch=math.asin(max(-1.0, min(1.0, g[0]))))
        if fix is not None and self.fuser.add_fix(stamp(msg), (fix["x"], fix["y"], fix["yaw"]),
                                                  weight=1.0 if fix["n_tags"] >= 2 else 0.5):
            self.last_fix = fix

    # ------------------------------------------------------------ sensors
    def on_odom(self, msg):
        pp, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.odom = (pp.x, pp.y, yaw_of(q))
        self.vel = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)
        if self.fuser is not None:
            self.fuser.add_odom(stamp(msg), self.odom)

    def on_imu(self, msg):
        q = msg.orientation
        self.grav = np.asarray(lab8_imu.gravity_body((q.w, q.x, q.y, q.z)), float)
        if not self.imu_seen and self.t0 is not None:
            self.get_logger().info("IMU messages arriving now")
        self.imu_seen = True
        self.imu_n += 1

    # ------------------------------------------------------------ control
    def uses_imu(self):
        return self.controller in IMU_CONTROLLERS or (self.policy is not None and self.policy.version >= 2)

    def command(self, pose, t, r):
        x, y, th = pose
        flat = np.array([0.0, 0.0, -1.0])
        grav = self.grav if self.controller in IMU_CONTROLLERS else flat
        if self.controller in ("lab8_int_terrain", "lab8_imu_terrain"):
            v, w, self.cstate = lab8_imu.control(np.array(pose), np.array(r), grav, self.params, self.cstate)
            return float(v), float(w)
        if self.base == "pp":                # carrot: the center reference pp_tau s ahead
            c_now = self.ref.sample(t, center=True)[0]
            c_ahead = self.ref.sample(t + self.pp_tau, center=True)[0]
        if self.controller in ("pp_terrain", "pp_imu_terrain"):
            v, w, self.cstate = pure_pursuit.pure_pursuit_imu(pose, c_now, c_ahead, grav, self.params, self.cstate)
            return float(v), float(w)
        base = None
        if self.base == "lab8":
            base = lab8_point_offset((x, y, th), r, self.k1, self.k2, self.l,
                                     shift_ref=(self.controller == "lab8_shift"), w_max=self.w_max)
        elif self.base == "lab8_tuned":      # k1 / k2: along / across the heading
            base = lab8_tuned((x, y, th), self.ref.sample(t + self.preview)[0], self.k1, self.k2,
                              self.l, w_max=self.w_max)
        elif self.base == "pp":
            base = pure_pursuit.pure_pursuit((x, y, th), c_now, c_ahead, self.pp_kv, w_max=self.w_max,
                                             ld_min=self.pp_ld_min)
        if self.policy is not None:          # the policy also sees the reference up to 1 s ahead
            rows = [self.ref.sample(t + k * CONTROL_PERIOD)[0] for k in rl_policy.LOOKAHEAD]
            v, w = self.policy((x, y, th), rows, base, grav=self.grav, vel=self.vel)
        else:
            v, w = base
        return float(v), float(w)

    def loop(self):
        if self.done or self.odom is None:
            return
        if self.fuser is not None and self.fuser.corr is None:     # need the map frame first
            return
        now = self.get_clock().now()
        if now.nanoseconds == 0:            # sim time not running yet
            return
        pose = self.fuser.pose(self.odom) if self.fuser is not None else self.odom
        x, y, th = pose
        if self.t0 is None:
            if self.controller != "lab8_shift":     # path starts at the offset point (class code)
                origin = (x + self.l * math.cos(th), y + self.l * math.sin(th), th)
            else:                           # path starts at the robot center
                origin = (x, y, th)
            self.ref.set_origin(origin)
            self.t0 = now
            self.publish_path(now)
            if self.uses_imu() and not self.imu_seen:
                self.get_logger().warn(f"no {self.imu_topic} message yet: running as if on flat ground")
            self.get_logger().info("Started.")
        t = (now - self.t0).nanoseconds * 1e-9
        if self.uses_imu() and not self.imu_seen and t > 2.0 and not self.imu_late_warned:
            self.get_logger().error(f"still no IMU after 2 s on {self.imu_topic}: check `ros2 topic list` and "
                                    f"-p imu_topic:=...; continuing as if on flat ground")
            self.imu_late_warned = True
        r, finished = self.ref.sample(t)
        v, w = self.command(pose, t, r)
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
        fix = self.last_fix or {}
        self.last_fix = None
        g = self.grav
        tip_mm = 1000 * float(tip_guard.margin(g))           # static tipping margin from the IMU alone
        if self.imu_seen and tip_mm < 5.0 and not self.tip_warned:
            self.get_logger().warn(f"close to tipping over: tipping point {tip_mm:.1f} mm from the support edge")
            self.tip_warned = True
        self.rows.append((t, x, y, th, *r, v, w, *self.odom,
                          fix.get("x", np.nan), fix.get("y", np.nan), fix.get("yaw", np.nan), fix.get("n_tags", 0),
                          g[0], g[1], math.degrees(math.atan2(-g[1], -g[2])), math.degrees(math.asin(max(-1.0, min(1.0, g[0])))),
                          tip_mm))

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
        ox, oy, oth = a[:, 12], a[:, 13], a[:, 14]
        summary = dict(
            trajectory=self.traj_name, family=self.ref.family, controller=self.controller,
            k1=self.k1, k2=self.k2, preview=self.preview, offset_l=self.l, w_max=self.w_max,
            pp_tau=self.pp_tau, pp_kv=self.pp_kv, pp_ld_min=self.pp_ld_min,
            policy=self.policy_path, params=None if self.params is None else self.params.tolist(),
            pose_source=self.pose_source, end_reason=reason,
            ref_duration_s=self.ref.duration, run_duration_s=float(t[-1]),
            center_rms_err_cm=float(np.sqrt(np.mean(center[active] ** 2)) * 100),
            center_max_err_cm=float(center[active].max() * 100),
            center_final_err_cm=float(center[-1] * 100),
            offset_point_rms_err_cm=float(np.sqrt(np.mean(point[active] ** 2)) * 100),
            saturated_pct=float(np.mean((np.abs(a[:, 10]) >= 0.2199) | (np.abs(a[:, 11]) >= self.w_max - 1e-4)) * 100),
            max_abs_roll_deg=float(np.abs(a[:, 21]).max()), max_abs_pitch_deg=float(np.abs(a[:, 22]).max()),
            min_tip_margin_mm=float(a[:, 23].min()),
            imu_msgs=self.imu_n,             # 0 = the IMU never arrived (slope treated as flat)
        )
        if self.fuser is not None:          # how far plain odometry was from the tag-corrected pose
            drift = np.hypot(x - ox, y - oy)
            summary.update(odom_drift_max_cm=float(drift.max() * 100), odom_drift_final_cm=float(drift[-1] * 100),
                           tag_fixes_used=self.fuser.n_fix, tag_fixes_rejected=self.fuser.n_rejected,
                           steps_with_fix_pct=float(np.mean(a[:, 18] > 0) * 100))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        header = ("t,x,y,theta,x_d,y_d,xdot_d,ydot_d,theta_d,thetadot_d,v_cmd,w_cmd,"
                  "odom_x,odom_y,odom_theta,tag_x,tag_y,tag_yaw,n_tags,g_fwd,g_left,roll_deg,pitch_deg,tip_margin_mm")
        np.savetxt(self.log_dir / f"{self.run_name}.csv", a, delimiter=",", header=header, comments="", fmt="%.5f")
        (self.log_dir / f"{self.run_name}.json").write_text(json.dumps(summary, indent=1))
        extra = (f" Odometry drift max {summary['odom_drift_max_cm']:.1f} cm." if self.fuser is not None else "")
        self.get_logger().info(
            f"Done ({reason}). Center RMS {summary['center_rms_err_cm']:.2f} cm, max "
            f"{summary['center_max_err_cm']:.2f} cm, offset-point RMS {summary['offset_point_rms_err_cm']:.2f} cm."
            f"{extra} Log: {self.log_dir / self.run_name}.csv")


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
