"""Runs the ROS node (tb3_tracking/track.py) without ROS and checks it drives
exactly like the simulation.

rclpy and the message types are replaced by small stand-ins; the node's own
code (parameters, reference placement, controllers, policies, logging) runs
unchanged. Each controller drives the ideal unicycle along the four shared
trajectories, and the node's logged error must equal the JAX simulation's
(tb3sim.runners on sim.Unicycle) for the same controller.

Run:  cd ~/tb3_project/sim && source ../.venv-sim/bin/activate && python test_node_offline.py
"""
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "tb3_tracking"))


# ------------------------------------------------------------ ROS stand-ins
class _Time:
    def __init__(self, ns):
        self.nanoseconds = ns

    def __sub__(self, other):
        return _Time(self.nanoseconds - other.nanoseconds)

    def to_msg(self):
        return self.nanoseconds


class _Clock:
    ns = 0

    def now(self):
        return _Time(_Clock.ns)


class _Logger:
    def info(self, msg):
        pass

    def warn(self, msg):
        pass

    def error(self, msg):
        pass


class _Pub:
    def __init__(self):
        self.last = None

    def publish(self, msg):
        self.last = msg


class _Node:
    overrides = {}

    def __init__(self, name):
        self.pubs, self.subs = [], []

    def declare_parameter(self, name, default):
        return types.SimpleNamespace(value=_Node.overrides.get(name, default))

    def get_logger(self):
        return _Logger()

    def get_clock(self):
        return _Clock()

    def create_publisher(self, typ, topic, depth):
        self.pubs.append(_Pub())
        return self.pubs[-1]

    def create_subscription(self, typ, topic, cb, depth):
        self.subs.append(cb)

    def create_timer(self, period, cb):
        return None

    def destroy_node(self):
        pass


def _ns(**kw):
    return types.SimpleNamespace(**kw)


class _Twist:
    def __init__(self):
        self.linear, self.angular = _ns(x=0.0, y=0.0, z=0.0), _ns(x=0.0, y=0.0, z=0.0)


class _Stamped:                                     # nav_msgs/Path, geometry_msgs/PoseStamped
    def __init__(self):
        self.header = _ns(frame_id="", stamp=None)
        self.poses = []
        self.pose = _ns(position=_ns(x=0.0, y=0.0, z=0.0), orientation=_ns(x=0.0, y=0.0, z=0.0, w=1.0))


class _Array:                                       # std_msgs/Float64MultiArray
    def __init__(self, data=()):
        self.data = list(data)


rclpy = types.ModuleType("rclpy")
rclpy.node = types.ModuleType("rclpy.node")
rclpy.node.Node = _Node
rclpy.executors = types.ModuleType("rclpy.executors")
rclpy.executors.ExternalShutdownException = RuntimeError
geometry_msgs = types.ModuleType("geometry_msgs")
geometry_msgs.msg = types.ModuleType("geometry_msgs.msg")
geometry_msgs.msg.Twist = _Twist
geometry_msgs.msg.PoseStamped = _Stamped
nav_msgs = types.ModuleType("nav_msgs")
nav_msgs.msg = types.ModuleType("nav_msgs.msg")
nav_msgs.msg.Odometry = object
nav_msgs.msg.Path = _Stamped
sensor_msgs = types.ModuleType("sensor_msgs")
sensor_msgs.msg = types.ModuleType("sensor_msgs.msg")
sensor_msgs.msg.Imu = object
rclpy.qos = types.ModuleType("rclpy.qos")
rclpy.qos.QoSProfile = lambda **kw: kw
rclpy.qos.qos_profile_sensor_data = "sensor_data"
rclpy.qos.DurabilityPolicy = _ns(TRANSIENT_LOCAL="transient_local")
std_msgs = types.ModuleType("std_msgs")
std_msgs.msg = types.ModuleType("std_msgs.msg")
std_msgs.msg.Float64MultiArray = _Array
for name, mod in {"rclpy": rclpy, "rclpy.node": rclpy.node, "rclpy.executors": rclpy.executors,
                  "rclpy.qos": rclpy.qos, "std_msgs": std_msgs, "std_msgs.msg": std_msgs.msg,
                  "geometry_msgs": geometry_msgs, "geometry_msgs.msg": geometry_msgs.msg,
                  "nav_msgs": nav_msgs, "nav_msgs.msg": nav_msgs.msg,
                  "sensor_msgs": sensor_msgs, "sensor_msgs.msg": sensor_msgs.msg}.items():
    sys.modules[name] = mod

from tb3_tracking import track                     # noqa: E402  (the real node, on the stand-ins)

from tb3sim.runners import BASE_OF, CONTROLLERS, Batch, policy_path, run   # noqa: E402
from tb3sim.sim import DT_CTRL, HALF_TRACK, WHEEL_MAX, WHEEL_R, Unicycle   # noqa: E402
from tb3sim.trajectories import SHARED, TRAJ_DIR, load   # noqa: E402


def odom(x, y, th, v=0.0, w=0.0):
    q = _ns(x=0.0, y=0.0, z=np.sin(th / 2), w=np.cos(th / 2))
    return _ns(pose=_ns(pose=_ns(position=_ns(x=x, y=y, z=0.0), orientation=q)),
               twist=_ns(twist=_ns(linear=_ns(x=v, y=0.0, z=0.0), angular=_ns(x=0.0, y=0.0, z=w))))


def unicycle_step(s, v, w):                         # = sim.Unicycle.step, in NumPy
    wl, wr = np.clip([(v - w * HALF_TRACK) / WHEEL_R, (v + w * HALF_TRACK) / WHEEL_R], -WHEEL_MAX, WHEEL_MAX)
    v, w = WHEEL_R * (wl + wr) / 2, WHEEL_R * (wr - wl) / (2 * HALF_TRACK)
    th_mid = s[2] + 0.5 * w * DT_CTRL
    return s + DT_CTRL * np.array([v * np.cos(th_mid), v * np.sin(th_mid), w])


def node_run(controller, traj, log_dir, start=(0.3, -0.2, 0.7), gains_file=None):
    """Drive the node on the unicycle from `start` (any pose: the node places the path there)."""
    _Node.overrides = dict(trajectory=traj, controller=controller, trajectory_dir=str(TRAJ_DIR),
                           log_dir=str(log_dir), run_name=f"{traj}_{controller}", goal_tol=0.0)
    if gains_file:
        _Node.overrides["gains_file"] = str(gains_file)
    if controller in BASE_OF:
        _Node.overrides["policy"] = str(policy_path(controller))
    node = track.Tracker()
    s = np.array(start, float)
    for i in range(100000):
        _Clock.ns = (i + 1) * 50_000_000
        node.subs[0](odom(*s))
        node.loop()
        if node.done:
            break
        cmd = node.pubs[0].last
        s = unicycle_step(s, cmd.linear.x, cmd.angular.z)
    return json.loads((Path(log_dir) / f"{traj}_{controller}.json").read_text())


import tune_classical as tc                           # noqa: E402  (lab8_tuned, pp_tuned)
from tb3_tracking.controllers import LAB8_TUNED, PP_TUNED   # noqa: E402

names = list(SHARED)
batch = Batch([load(n) for n in names])
sim = Unicycle()
tc.SIMS["unicycle"] = Unicycle
tuned = json.loads((ROOT / "results" / "tuned_classical.json").read_text())
ok = all(tuned[c][k] == d[k] for c, d in (("lab8", LAB8_TUNED), ("pp", PP_TUNED)) for k in d)
if not ok:
    print("FAIL: the tuned numbers in controllers.py are not the ones in results/tuned_classical.json")


def sim_rms_cm(c):
    if c.endswith("_tuned"):                        # tune_classical.py's controllers, same unicycle
        params = [tuned[c[:-6]][k] for k in tc.NAMES[c[:-6]]]
        return tc.run("unicycle", c, tc.batch(names), params)[0] * 100
    return run(sim, c, batch)[0]["rms_err"][0] * 100


print(f"{"controller":<16} " + " ".join(f"{n:>15}" for n in names) + "   (RMS cm: ROS node / simulation)")
with tempfile.TemporaryDirectory() as tmp:
    for c in list(CONTROLLERS) + ["lab8_tuned", "pp_tuned"]:
        if c in BASE_OF and not policy_path(c).exists():
            print(f"{c:<11} skipped: no {policy_path(c).name} yet")
            continue
        sims = sim_rms_cm(c)
        cells = []
        for j, n in enumerate(names):
            node_rms = node_run(c, n, tmp)["offset_point_rms_err_cm"]
            sim_rms = float(sims[j])
            ok &= abs(node_rms - sim_rms) < 0.01
            cells.append(f"{node_rms:6.3f} / {sim_rms:6.3f}")
        print(f"{c:<16} " + " ".join(f"{x:>15}" for x in cells))

# Terrain controllers (*_terrain, sim/tune_gains.py) on flat floor: the node vs the simulation's
# sensor rollout (sim.make_sensor_rollout, the one tune_gains.py and benchmark_terrain.py use),
# with non-default gains so the integral and the tuned pure pursuit are exercised.
# On flat floor the IMU reads (0, 0, -1), so the feedforward is zero for both; the tip
# guard still limits hard braking (same code on both sides).
import jax.numpy as jnp  # noqa: E402
from tb3sim.controllers import SENSOR_CONTROLLERS, sensor_refs  # noqa: E402
from tb3sim.sim import make_sensor_rollout  # noqa: E402

GAINS = {"lab8_int_terrain": [2.5, 3.0, 1.5, 0.05, 0.0, 0.0, 0.0],
         "lab8_imu_terrain": [2.0, 2.5, 1.0, 0.03, 0.1, 1.0, 1.0],
         "pp_terrain": [0.3, 6.0, 0.0, 0.0, 0.0], "pp_imu_terrain": [0.45, 3.0, 0.1, -1.0, 1.0]}   # last = tip guard
refs12 = sensor_refs(batch.refs, batch.lens)
init = np.tile(np.array([[-0.10, 0.0, 0.0]], np.float32), (len(names), 1))
rollouts = {}
with tempfile.TemporaryDirectory() as tmp:
    gfile = Path(tmp) / "gains.json"
    gfile.write_text(json.dumps({k: dict(params=v) for k, v in GAINS.items()}))
    for c, prm in GAINS.items():
        key = c.split("_")[0]
        if key not in rollouts:
            rollouts[key] = make_sensor_rollout(sim, *SENSOR_CONTROLLERS[key])
        out = rollouts[key](refs12, np.tile(np.array(prm, np.float32), (len(names), 1)), init)
        from tb3sim.sim import metrics  # noqa: E402
        m = metrics(jnp.asarray(batch.refs), jnp.asarray(batch.lens), out["poses"], out["cmds"],
                    eval_offset=jnp.full(len(names), 0.10), w_max=2.0)
        cells = []
        for j, n in enumerate(names):
            node_rms = node_run(c, n, tmp, gains_file=gfile)["offset_point_rms_err_cm"]
            sim_rms = float(m["rms_err"][j] * 100)
            ok &= abs(node_rms - sim_rms) < 0.01
            cells.append(f"{node_rms:6.3f} / {sim_rms:6.3f}")
        print(f"{c:<16} " + " ".join(f"{x:>15}" for x in cells))
print("PASS" if ok else "FAIL: the node and the simulation differ by more than 0.01 cm")
sys.exit(0 if ok else 1)
