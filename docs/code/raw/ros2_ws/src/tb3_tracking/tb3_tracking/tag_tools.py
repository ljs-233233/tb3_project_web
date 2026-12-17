"""AR-tag helpers for pose_source:=artag runs.

    ros2 run tb3_tracking tag_tools sheet --ids 0-11 --size 0.10 --out ~/tags
        one PNG per tag (print at 100 % scale; the black square must measure --size),
        plus a tag-map YAML template to fill in with where each tag was mounted
    ros2 run tb3_tracking tag_tools check --ros-args -p tag_map:=... (camera params as in track)
        live: prints the robot pose from the tags (and which tags it sees), to check
        coverage before a run. Drive or carry the robot around the course.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np


def parse_ids(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def sheet(ids, size, dictionary, out, dpi=300):
    import cv2
    aruco = cv2.aruco
    d = aruco.getPredefinedDictionary(getattr(aruco, dictionary))
    px = int(round(size / 0.0254 * dpi))
    margin = px // 4
    out = Path(out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for i in ids:
        img = aruco.generateImageMarker(d, i, px) if hasattr(aruco, "generateImageMarker") else aruco.drawMarker(d, i, px)
        page = np.full((px + 2 * margin + 60, px + 2 * margin), 255, np.uint8)
        page[margin:margin + px, margin:margin + px] = img
        cv2.putText(page, f"{dictionary} id {i}  black square = {size * 100:.1f} cm  (print at 100 %, {dpi} dpi)",
                    (margin, px + margin + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * dpi / 300, 0, 1)
        cv2.imwrite(str(out / f"tag_{i:02d}.png"), page)
    lines = ["# Tag poses in the course frame: printed patch lower-left corner = (0, 0),",
             "# x along the tile columns, meters / degrees. Vertical boards: xy, z = height of",
             "# the tag center, facing = direction the printed side looks (0 = +x, 90 = +y).",
             f"tag_size: {size}", f"dictionary: {dictionary}", "tags:"]
    lines += [f"  {i}: {{xy: [0.0, 0.0], z: 0.15, facing: 0}}" for i in ids]
    (out / "arena_tags.yaml").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(ids)} tags and arena_tags.yaml to {out}")


def check(args):
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, CompressedImage
    import cv2
    from tb3_tracking import artag

    class Check(Node):
        def __init__(self):
            super().__init__("tag_check")
            p = self.declare_parameter
            self.tag_map = artag.load_tag_map(Path(p("tag_map", "").value).expanduser())
            self.T_base_cam = artag.camera_transform(p("cam_xyz", artag.LAB_CAM_XYZ).value,
                                                     p("cam_rpy", artag.LAB_CAM_RPY).value)
            self.loc = None
            image, info = artag.camera_topics(p("robot_name", os.environ.get("ROBOT_NAME", "")).value)
            self.create_subscription(CameraInfo, p("camera_info_topic", info).value, self.on_info, 1)
            self.create_subscription(CompressedImage, p("image_topic", image).value, self.on_image, 1)

        def on_info(self, msg):
            if self.loc is None:
                self.loc = artag.TagLocalizer(self.tag_map, msg.k, msg.d, self.T_base_cam)

        def on_image(self, msg):
            if self.loc is None:
                return
            img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_GRAYSCALE)
            fix = self.loc.locate(img)
            if fix is None:
                self.get_logger().info("no known tag in view")
            else:
                self.get_logger().info(
                    f"x={fix['x']:.3f} y={fix['y']:.3f} yaw={np.degrees(fix['yaw']):.1f} deg "
                    f"roll={np.degrees(fix['roll']):.1f} pitch={np.degrees(fix['pitch']):.1f} "
                    f"tags {fix['ids']} reproj {fix['err_px']:.2f} px")

    rclpy.init(args=args)
    node = Check()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "check":
        return check(argv[1:])
    ap = argparse.ArgumentParser(prog="tag_tools", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet", help="printable tags + tag-map template")
    s.add_argument("--ids", default="0-11")
    s.add_argument("--size", type=float, default=0.10, help="black square edge, m")
    s.add_argument("--dictionary", default="DICT_4X4_50")
    s.add_argument("--out", default="~/tb3_project/runs/tags")
    sub.add_parser("check", help="live pose from tags (ROS)")
    a = ap.parse_args(argv)
    sheet(parse_ids(a.ids), a.size, a.dictionary, a.out)


if __name__ == "__main__":
    main()
