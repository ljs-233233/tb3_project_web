"""Robot pose from AR tags (ArUco markers) seen by the robot's own camera.

Used only when the tracking node runs with pose_source:=artag, as ground truth
in case wheel odometry drifts on uneven terrain. It never tells the controller
anything about the terrain: only where the robot is.

Setup:
    - Tags are fixed in the arena at known poses (tag map YAML, course frame:
      the printed patch's lower-left corner is (0, 0), x along the tile columns).
    - The camera is fixed on the robot at a known pose (cam_xyz, cam_rpy in the
      robot frame base_footprint: x forward, y left, z up; the camera looks
      along its own x axis, ROS camera_link convention).
    - The camera is calibrated (sensor_msgs/CameraInfo: K and distortion).

Per image: detect tags; with 2+ known tags in view, one PnP over all their
corners (map frame) gives the camera pose (SQPNP + Levenberg-Marquardt refine;
well conditioned because the points are spread out). With a single tag, both
IPPE solutions of the planar problem are tried and the one that leaves the
robot nearly level wins (a lone small tag is often ambiguous). Then
    T_map_base = T_map_cam * inv(T_base_cam).
Tags whose own reprojection error is large are dropped first.
Result: horizontal pose (x, y, yaw) plus roll/pitch (to cross-check the IMU).
Size the tags so they are >= ~40 px wide at the farthest distance.

Works with OpenCV >= 4.7 (cv2.aruco.ArucoDetector) and the older API in
Ubuntu 22.04's python3-opencv 4.5 (cv2.aruco.detectMarkers).
"""
import math

import numpy as np

try:
    import cv2
except ImportError:            # only needed with pose_source:=artag
    cv2 = None

# camera_link (x forward, y left, z up) -> OpenCV optical frame (x right, y down, z forward)
R_LINK_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

# Camera mount of the lab TurtleBots, from lab 4 (tag_launch.py: base_link -> camera 0.115 m
# ahead, z = 0, optical rotation roll -90 deg, yaw -90 deg = camera_link rpy 0 here), in
# base_footprint (base_link is 0.010 m above it). 640 x 480 images on /<robot>/image_raw.
# z only matters a little (tilt on bumps): measure the lens height and pass cam_xyz if known.
LAB_CAM_XYZ = [0.115, 0.0, 0.010]
LAB_CAM_RPY = [0.0, 0.0, 0.0]


def camera_topics(robot=""):
    """(image_topic, camera_info_topic): /<robot>/... as on the lab robots, else /camera/..."""
    prefix = f"/{robot.strip('/')}" if robot.strip("/") else "/camera"
    return f"{prefix}/image_raw/compressed", f"{prefix}/camera_info"


def rpy_matrix(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = map(lambda a: getattr(math, a[0])(a[1]),
                                 (("cos", roll), ("sin", roll), ("cos", pitch), ("sin", pitch), ("cos", yaw), ("sin", yaw)))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def transform(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return transform(R.T, -R.T @ t)


def camera_transform(cam_xyz, cam_rpy_deg):
    """T_base_cam (optical frame) from the camera's mounting pose on the robot."""
    R_link = rpy_matrix(*np.radians(cam_rpy_deg))
    return transform(R_link @ R_LINK_OPTICAL, np.asarray(cam_xyz, float))


def tag_transform(entry):
    """T_map_tag from a tag-map entry. Either
        {xy: [x, y], z: height of the tag center, facing: deg}  (tag on a vertical board;
         facing = direction the printed side looks, 0 = +x)
    or  {xyz: [x, y, z], rpy: [r, p, y] deg}  (any orientation; tag z axis = out of the print).
    Tag frame: x = right and y = up as seen from the front, z = out of the print."""
    if "facing" in entry:
        f = math.radians(entry["facing"])
        z = np.array([math.cos(f), math.sin(f), 0.0])
        y = np.array([0.0, 0.0, 1.0])
        x = np.cross(y, z)
        return transform(np.stack([x, y, z], 1), [entry["xy"][0], entry["xy"][1], entry["z"]])
    return transform(rpy_matrix(*np.radians(entry["rpy"])), entry["xyz"])


def load_tag_map(path):
    """YAML: {tag_size: m, dictionary: DICT_4X4_50, tags: {id: entry}}."""
    import yaml
    with open(path) as f:
        d = yaml.safe_load(f)
    return dict(size=float(d["tag_size"]), dictionary=d.get("dictionary", "DICT_4X4_50"),
                tags={int(k): tag_transform(v) for k, v in d["tags"].items()})


def make_detector(dictionary="DICT_4X4_50"):
    """Returns detect(gray) -> (corners list of [4, 2], ids array or None)."""
    if cv2 is None:
        raise ImportError("pose_source:=artag needs OpenCV (python3-opencv)")
    aruco = cv2.aruco
    d = aruco.getPredefinedDictionary(getattr(aruco, dictionary))
    if hasattr(aruco, "ArucoDetector"):                          # OpenCV >= 4.7
        p = aruco.DetectorParameters()
        p.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        det = aruco.ArucoDetector(d, p)

        def detect(gray):
            corners, ids, _ = det.detectMarkers(gray)
            return [c.reshape(4, 2) for c in corners], ids
    else:                                                        # OpenCV 4.5 (Ubuntu 22.04)
        p = aruco.DetectorParameters_create()
        p.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX

        def detect(gray):
            corners, ids, _ = aruco.detectMarkers(gray, d, parameters=p)
            return [c.reshape(4, 2) for c in corners], ids
    return detect


def yaw_pitch_roll(R):
    yaw = math.atan2(R[1, 0], R[0, 0])
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    return yaw, pitch, roll


class TagLocalizer:
    """locate(image, roll, pitch) -> dict(x, y, yaw, z, n_tags, err_px, ids, planar) in the
    map (course) frame, or None when no known tag is usable.

    roll, pitch: the robot's tilt from the IMU (rad). When given (the normal case),
    the 6-DOF tag solution is refined with the tilt held at the IMU values and the
    height held near z_prior: only x, y, yaw (and z, weakly) are fitted to all tag
    corners. That is much better conditioned than a free 6-DOF solve, whose tilt
    trades off against sideways position when the tags are small or far."""

    def __init__(self, tag_map, K, dist, T_base_cam, max_err_px=3.0, z_prior=0.02, z_sigma_px=0.03):
        self.map = tag_map
        self.K, self.dist = np.asarray(K, float).reshape(3, 3), np.asarray(dist, float).ravel()
        self.T_cam_base = inv(T_base_cam)
        self.detect = make_detector(tag_map["dictionary"])
        s = tag_map["size"] / 2
        # ArUco corner order: top-left, top-right, bottom-right, bottom-left (tag frame, y up)
        self.obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)
        self.max_err_px = max_err_px
        self.z_prior, self.z_sigma = z_prior, z_sigma_px          # 3 cm of height ~ 1 px of residual

    def _base_pose(self, rvec, tvec):
        T_map_cam = inv(transform(cv2.Rodrigues(rvec)[0], np.asarray(tvec).ravel()))
        return T_map_cam @ self.T_cam_base

    def _project_base(self, obj, x, y, yaw, z, roll, pitch):
        T_cam_map = inv(transform(rpy_matrix(roll, pitch, yaw), [x, y, z]) @ inv(self.T_cam_base))
        proj, _ = cv2.projectPoints(obj, cv2.Rodrigues(T_cam_map[:3, :3])[0], T_cam_map[:3, 3], self.K, self.dist)
        return proj.reshape(-1)

    def _refine_planar(self, obj, img, p, roll, pitch, iters=30):
        """Levenberg-Marquardt on (x, y, yaw, z) with roll/pitch fixed. Returns params, RMS px error."""
        p = np.array(p, float)
        target = img.reshape(-1)

        def resid(q):
            return np.concatenate([self._project_base(obj, *q, roll, pitch) - target,
                                   [(q[3] - self.z_prior) / self.z_sigma]])
        r = resid(p)
        cost, mu = r @ r, 1e-3
        for _ in range(iters):
            J = np.stack([(resid(p + e) - r) / 1e-6 for e in np.eye(4) * 1e-6], 1)
            A, g = J.T @ J, J.T @ r
            while True:
                dp = np.linalg.solve(A + mu * np.diag(np.diag(A) + 1e-9), -g)
                r2 = resid(p + dp)
                if r2 @ r2 < cost:
                    p, r, cost, mu = p + dp, r2, r2 @ r2, mu * 0.3
                    break
                mu *= 10
                if mu > 1e8:
                    break
            if mu > 1e8 or np.abs(dp).max() < 1e-7:
                break
        e = (self._project_base(obj, *p, roll, pitch) - target).reshape(-1, 2)
        return p, float(np.sqrt(np.mean(np.sum(e ** 2, 1))))

    def locate(self, image, roll=None, pitch=None):
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids = self.detect(gray)
        if ids is None:
            return None
        obj, img, used = [], [], []
        for c, i in zip(corners, np.asarray(ids).ravel()):
            T_map_tag = self.map["tags"].get(int(i))
            if T_map_tag is None:
                continue
            ok, rvec, tvec = cv2.solvePnP(self.obj, c.astype(np.float64), self.K, self.dist,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok or self._reproj(self.obj, c, rvec, tvec) > self.max_err_px:
                continue
            obj.append((T_map_tag[:3, :3] @ self.obj.T).T + T_map_tag[:3, 3])
            img.append(c.astype(np.float64))
            used.append(int(i))
        if not used:
            return None
        obj, img = np.concatenate(obj), np.concatenate(img)
        if len(used) >= 2:
            ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                return None
            rvec, tvec = cv2.solvePnPRefineLM(obj, img, self.K, self.dist, rvec, tvec)
            T = self._base_pose(rvec, tvec)
            candidates = [T]
        else:                                     # one tag: pick the IPPE solution that keeps the robot level
            n, rvecs, tvecs, _ = cv2.solvePnPGeneric(self.obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            T_tag = self.map["tags"][used[0]]
            best, candidates = None, []
            for rv, tv in zip(rvecs, tvecs):
                Tc = T_tag @ inv(transform(cv2.Rodrigues(rv)[0], tv.ravel())) @ self.T_cam_base
                candidates.append(Tc)
                tilt = math.acos(max(-1.0, min(1.0, Tc[2, 2])))
                if best is None or tilt < best[0]:
                    best = (tilt, Tc)
            T = best[1]
            rvec, tvec = cv2.Rodrigues(inv(T @ inv(self.T_cam_base))[:3, :3])[0], inv(T @ inv(self.T_cam_base))[:3, 3]
        yaw6, pitch6, roll6 = yaw_pitch_roll(T[:3, :3])
        if roll is not None and pitch is not None:
            fits = [self._refine_planar(obj, img, (Tc[0, 3], Tc[1, 3], yaw_pitch_roll(Tc[:3, :3])[0], self.z_prior),
                                        roll, pitch) for Tc in candidates]
            q, err = min(fits, key=lambda f: f[1])
            x, y, yaw, z = q
            yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        else:
            x, y, yaw, z, roll, pitch = T[0, 3], T[1, 3], yaw6, T[2, 3], roll6, pitch6
            err = self._reproj(obj, img, rvec, tvec)
        if err > self.max_err_px:
            return None
        return dict(x=float(x), y=float(y), yaw=float(yaw), z=float(z), roll=float(roll), pitch=float(pitch),
                    n_tags=len(used), err_px=err, ids=used, planar=roll is not None)

    def _reproj(self, obj, img, rvec, tvec):
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, self.dist)
        return float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, 1))))
