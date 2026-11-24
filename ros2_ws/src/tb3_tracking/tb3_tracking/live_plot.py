"""Live view of a tracking run: the robot moving over the ideal trajectory, saved as a GIF.

Start it first, then the track node in another terminal:

    ros2 run tb3_tracking live_plot
    ros2 run tb3_tracking track --ros-args -p trajectory:=eight -p controller:=lab8 -p log_dir:=~/tb3_project/runs/real

It draws exactly what the track node uses (subscribes to /tracking/reference_path
and /tracking/state, which track publishes), so the picture and the logged error
agree. When the run ends (no state for idle_timeout seconds) or on Ctrl+C, it
writes the GIF and exits.

Parameters
    out             GIF path (default <out_dir>/live_<time>.gif)
    out_dir         default ~/tb3_project/runs/live
    show            open a live window (default true; without a display it only records)
    speed           GIF playback speed, 1.0 = real time (default)
    fps             GIF frames per second (default 10)
    idle_timeout    seconds without state after the run started = run over (default 3.0)
    refresh_hz      live window redraw rate (default 10)
"""
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Path as PathMsg
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Float64MultiArray

from tb3_tracking import plot_run


class LivePlot(Node):
    def __init__(self):
        super().__init__("tb3_live_plot")
        p = self.declare_parameter
        self.out = p("out", "").value
        self.out_dir = Path(p("out_dir", "~/tb3_project/runs/live").value).expanduser()
        self.speed = float(p("speed", 1.0).value)
        self.fps = float(p("fps", 10.0).value)
        self.idle_timeout = float(p("idle_timeout", 3.0).value)
        self.refresh = 1.0 / float(p("refresh_hz", 10.0).value)
        self.show = plot_run.setup_backend(bool(p("show", True).value))

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(PathMsg, "/tracking/reference_path", self.on_path, latched)
        self.create_subscription(Float64MultiArray, "/tracking/state", self.on_state, 100)
        self.path = None
        self.run = plot_run.empty_run()
        self.last_state = None            # wall time of the last state message
        self.fig = None
        self.done = False
        self.get_logger().info("Waiting for the track node (/tracking/reference_path)..."
                               + ("" if self.show else " No display: recording only, GIF at the end."))

    def on_path(self, msg):
        if self.path is not None:
            return
        self.path = np.array([(ps.pose.position.x, ps.pose.position.y) for ps in msg.poses])
        self.get_logger().info(f"Got the ideal trajectory ({len(self.path)} points). Recording.")
        if self.show:
            import matplotlib.pyplot as plt
            plt.ion()
            self.fig = plot_run.RunFigure(self.path, "live: robot vs ideal trajectory")
            plt.show(block=False)

    def on_state(self, msg):
        if self.path is None or len(msg.data) != len(plot_run.FIELDS):
            return
        for k, v in zip(plot_run.FIELDS, msg.data):
            self.run[k].append(v)
        self.last_state = time.monotonic()

    def redraw(self):
        if self.fig is None or not self.run["t"]:
            return
        import matplotlib.pyplot as plt
        run = plot_run.as_arrays(self.run)
        self.fig.fit(run)
        self.fig.draw(run, len(run["t"]) - 1)
        self.fig.fig.canvas.draw_idle()
        plt.pause(0.001)

    def run_over(self):
        return self.last_state is not None and time.monotonic() - self.last_state > self.idle_timeout

    def save(self):
        if not self.run["t"] or self.path is None:
            self.get_logger().info("Nothing recorded: no GIF written.")
            return
        out = Path(self.out).expanduser() if self.out else \
            self.out_dir / f"live_{time.strftime('%Y%m%d-%H%M%S')}.gif"
        plot_run.save_gif(self.path, self.run, out, "robot vs ideal trajectory", fps=self.fps, speed=self.speed,
                          log=print)


def main(args=None):
    rclpy.init(args=args)
    node = LivePlot()
    last_draw = 0.0
    try:
        while rclpy.ok() and not node.run_over():
            rclpy.spin_once(node, timeout_sec=0.02)
            if node.show and time.monotonic() - last_draw > node.refresh:
                node.redraw()
                last_draw = time.monotonic()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.save()                       # plain print inside: the ROS context may be gone after Ctrl+C
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
