"""Fuse wheel odometry (smooth, 20+ Hz, drifts) with AR-tag fixes (absolute, slower,
delayed, sometimes missing) into the pose the controller uses.

Keeps a map->odom correction C (2D rigid transform):  pose_map = C o pose_odom.
Each tag fix is time-stamped at the image; the odometry pose at that same time
is interpolated from a short buffer, so camera latency does not bias it. The
correction implied by the fix is blended in with gain `gain` (0..1). A fix that
disagrees with the current estimate by more than max_jump (m) / max_jump_yaw
(rad) is rejected, unless `reset_after` such fixes in a row agree with each
other (then the correction is reset: the robot really was elsewhere).
Without fixes the pose is plain odometry plus the last correction.
"""
import math
from collections import deque


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def compose(a, b):
    """a o b for 2D poses (x, y, yaw)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2]))


def invert(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])


class PoseFuser:
    def __init__(self, gain=0.15, max_jump=0.3, max_jump_yaw=0.5, reset_after=5, history=3.0):
        self.gain, self.max_jump, self.max_jump_yaw = gain, max_jump, max_jump_yaw
        self.reset_after, self.history = reset_after, history
        self.buf = deque()
        self.corr = None
        self.rejected = []
        self.n_fix = self.n_rejected = 0

    def add_odom(self, t, pose):
        self.buf.append((t, tuple(pose)))
        while self.buf and self.buf[0][0] < t - self.history:
            self.buf.popleft()

    def odom_at(self, t):
        """Odometry pose at time t (linear interpolation; None if t is outside the buffer)."""
        if not self.buf or t < self.buf[0][0] or t > self.buf[-1][0] + 0.1:
            return None
        prev = self.buf[0]
        for cur in self.buf:
            if cur[0] >= t:
                if cur[0] == prev[0]:
                    return cur[1]
                a = (t - prev[0]) / (cur[0] - prev[0])
                p, q = prev[1], cur[1]
                return (p[0] + a * (q[0] - p[0]), p[1] + a * (q[1] - p[1]), wrap(p[2] + a * wrap(q[2] - p[2])))
            prev = cur
        return self.buf[-1][1]

    def add_fix(self, t, pose_map, weight=1.0):
        """Returns True if the fix was used. weight scales the blending gain (e.g. 0.5 for
        a fix from a single tag, which is less precise than one from several)."""
        o = self.odom_at(t)
        if o is None:
            return False
        c_meas = compose(tuple(pose_map), invert(o))
        if self.corr is None:
            self.corr = c_meas
            self.n_fix += 1
            return True
        pred = compose(self.corr, o)
        if (math.hypot(pred[0] - pose_map[0], pred[1] - pose_map[1]) > self.max_jump
                or abs(wrap(pred[2] - pose_map[2])) > self.max_jump_yaw):
            self.n_rejected += 1
            self.rejected = (self.rejected + [c_meas])[-self.reset_after:]
            r = self.rejected
            if len(r) == self.reset_after and all(
                    math.hypot(x[0] - r[-1][0], x[1] - r[-1][1]) < 0.05 for x in r):
                self.corr, self.rejected = c_meas, []
                return True
            return False
        self.rejected = []
        g = self.gain * weight
        self.corr = (self.corr[0] + g * (c_meas[0] - self.corr[0]), self.corr[1] + g * (c_meas[1] - self.corr[1]),
                     wrap(self.corr[2] + g * wrap(c_meas[2] - self.corr[2])))
        self.n_fix += 1
        return True

    def pose(self, odom_pose):
        """Pose for the controller: corrected odometry (plain odometry before the first fix)."""
        return tuple(odom_pose) if self.corr is None else compose(self.corr, tuple(odom_pose))
