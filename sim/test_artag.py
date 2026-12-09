"""Checks the AR-tag ground truth used by the ROS node with pose_source:=artag.

1. TagLocalizer: synthetic camera images (tags from config/arena_tags.yaml warped
   into a calibrated pinhole camera; two cameras: the lab robots' (640x480, front mount
   from lab 4, artag.LAB_CAM_XYZ; focal length 500 px assumed, a typical webcam) and a
   1280x720 one on top of the robot), robot tilted up to
   10 deg like on the terrain, pixel noise; IMU tilt with 0.5 deg noise) ->
   recovered robot pose vs the true one, per single image. Pass: median within
   1.5 cm (lab camera: 3 cm), 95 % within 10 cm and 4 deg (the tail is IMU tilt error x distance to
   the tags, and single-tag views); odometry fusion then averages the fixes.
2. PoseFuser: odometry with drift (scale + heading), tag fixes as noisy as in test 1
   (3 cm, 2 deg) that arrive late, are missing 30 % of the time and are sometimes
   wild outliers -> fused pose vs truth. Pass: fused RMS < 2 cm, max < 5 cm.

Run:  cd ~/tb3_project/sim && source ../.venv-sim/bin/activate && python test_artag.py
"""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

PKG = Path(__file__).resolve().parent.parent / "ros2_ws" / "src" / "tb3_tracking"
sys.path.insert(0, str(PKG))
from tb3_tracking import artag  # noqa: E402
from tb3_tracking.pose_fusion import PoseFuser, compose, wrap  # noqa: E402

rng = np.random.default_rng(0)
DIST = np.zeros(5)
# name -> (width, height, focal length px, camera xyz on the robot, tag size m)
# 640x480 needs bigger tags for the same pixel size: 20 cm (the map's 15 cm suit 1280x720)
# + the pass limit on the median position error (m): half the pixels -> about twice the error
CAMERAS = {"lab camera 640x480, front mount, 20 cm tags": (640, 480, 500.0, artag.LAB_CAM_XYZ, 0.20, 0.03),
           "1280x720 on top of the robot, 15 cm tags": (1280, 720, 900.0, [-0.032, 0.0, 0.20], None, 0.015)}
tag_map = artag.load_tag_map(PKG / "config" / "arena_tags.yaml")
aruco = cv2.aruco
dictionary = aruco.getPredefinedDictionary(getattr(aruco, tag_map["dictionary"]))


def render(T_map_base):
    """Grayscale image the robot's camera would see (tags only, gray background)."""
    img = np.full((H, W), 170, np.uint8)
    T_cam_map = artag.inv(T_map_base @ T_base_cam)
    s = tag_map["size"] / 2
    m = s * 1.25                                                   # white quiet zone around the tag
    for i, T_map_tag in tag_map["tags"].items():
        T = T_cam_map @ T_map_tag
        corners = np.array([[-m, m, 0], [m, m, 0], [m, -m, 0], [-m, -m, 0], [0, 0, 0]])
        pc = (T[:3, :3] @ corners.T).T + T[:3, 3]
        if (pc[:, 2] < 0.05).any() or T[2, 2] > -0.2:              # behind the camera or seen edge-on/back
            continue
        uv = (K @ (pc.T / pc[:, 2])).T[:, :2]
        if (uv[:4] < -50).any() or (uv[:4, 0] > W + 50).any() or (uv[:4, 1] > H + 50).any():
            continue
        px = 200
        tag = aruco.generateImageMarker(dictionary, i, px)
        q = int(px * (m - s) / (2 * s))
        tile = np.full((px + 2 * q, px + 2 * q), 255, np.uint8)
        tile[q:q + px, q:q + px] = tag
        n = tile.shape[0]
        src = np.array([[0, 0], [n, 0], [n, n], [0, n]], np.float32)
        Hm = cv2.getPerspectiveTransform(src, uv[:4].astype(np.float32))
        warped = cv2.warpPerspective(tile, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(tile, 255), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
        img[mask] = warped[mask]
    img = img.astype(float) + rng.normal(0, 3.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 1. localizer
ok1 = True
base_map = tag_map
for cam_name, (W, H, f, cam_xyz, size, med_max) in CAMERAS.items():
  rng = np.random.default_rng(0)                                   # same poses for every camera
  tag_map = dict(base_map, size=size or base_map["size"])
  K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
  T_base_cam = artag.camera_transform(cam_xyz, artag.LAB_CAM_RPY)
  loc = artag.TagLocalizer(tag_map, K, DIST, T_base_cam)
  errs, seen = [], 0
  for _ in range(60):
      x, y = rng.uniform(0.0, 1.5, 2)
      yaw = rng.uniform(-math.pi, math.pi)
      roll, pitch = np.radians(rng.uniform(-10, 10, 2))             # tilted by the terrain
      T = artag.transform(artag.rpy_matrix(roll, pitch, yaw), [x, y, rng.uniform(0.0, 0.05)])
      imu_roll, imu_pitch = roll + np.radians(rng.normal(0, 0.5)), pitch + np.radians(rng.normal(0, 0.5))
      fix = loc.locate(render(T), roll=imu_roll, pitch=imu_pitch)       # tilt from the IMU (0.5 deg noise)
      if fix is None:
          continue
      seen += 1
      errs.append((math.hypot(fix["x"] - x, fix["y"] - y), abs(wrap(fix["yaw"] - yaw))))
  errs = np.array(errs)
  print(f"1. localizer, {cam_name}: tags in view in {seen}/60 random poses; position error median {np.median(errs[:, 0]) * 100:.2f} cm, "
        f"95 % {np.percentile(errs[:, 0], 95) * 100:.2f} cm, max {errs[:, 0].max() * 100:.2f} cm; "
        f"yaw median {np.degrees(np.median(errs[:, 1])):.2f} deg, 95 % {np.degrees(np.percentile(errs[:, 1], 95)):.2f} deg")
  ok1 &= bool(seen >= 45 and np.median(errs[:, 0]) < med_max and np.percentile(errs[:, 0], 95) < 0.10
         and np.degrees(np.percentile(errs[:, 1], 95)) < 4.0)

# ---------------------------------------------------------------- 2. fusion
dt, n = 0.02, 3000                                                 # 60 s of odometry at 50 Hz
truth = np.zeros((n, 3))
odom = np.zeros((n, 3))
for k in range(1, n):
    v, w = 0.15, 0.25 * math.sin(0.05 * k * dt * 2 * math.pi)
    truth[k] = compose(tuple(truth[k - 1]), (v * dt, 0.0, w * dt))
    odom[k] = compose(tuple(odom[k - 1]), (1.03 * v * dt, 0.0, w * dt + 0.0001))   # 3 % scale, 0.3 deg/s yaw drift
fuser = PoseFuser()                                           # node defaults
err_fused, err_odom, n_out, pending = [], [], 0, []
for k in range(n):
    t = k * dt
    fuser.add_odom(t, odom[k])
    if k % 5 == 0 and rng.random() > 0.3:                          # 10 Hz camera, 30 % dropouts
        meas = truth[k] + np.array([rng.normal(0, 0.03), rng.normal(0, 0.03), rng.normal(0, 0.035)])  # ~ test 1
        if rng.random() < 0.05:
            meas[:2] += rng.choice([-1, 1], 2) * 0.6                # wild outlier
            n_out += 1
        pending.append((t + 0.12, t, meas))                         # arrives 120 ms later, stamped at the image
    while pending and pending[0][0] <= t:
        _, ts, meas = pending.pop(0)
        fuser.add_fix(ts, meas)
    f = fuser.pose(odom[k])
    if k > 100:
        err_fused.append(math.hypot(f[0] - truth[k, 0], f[1] - truth[k, 1]))
        err_odom.append(math.hypot(odom[k, 0] - truth[k, 0], odom[k, 1] - truth[k, 1]))
err_fused, err_odom = np.array(err_fused), np.array(err_odom)
print(f"2. fusion: odometry alone ends {err_odom[-1] * 100:.1f} cm off (max {err_odom.max() * 100:.1f}); fused "
      f"RMS {np.sqrt(np.mean(err_fused ** 2)) * 100:.2f} cm, max {err_fused.max() * 100:.2f} cm; "
      f"{fuser.n_fix} fixes used, {fuser.n_rejected} rejected ({n_out} outliers injected)")
ok2 = np.sqrt(np.mean(err_fused ** 2)) < 0.02 and err_fused.max() < 0.05 and fuser.n_rejected >= n_out
print("PASS" if ok1 and ok2 else "FAIL")
