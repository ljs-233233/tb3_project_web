"""How long one control step of each controller takes in the ROS node's NumPy code (indicative).

Times the node's own functions (ros2_ws/src/tb3_tracking) on one CPU core of the machine that runs
this script (NOT the lab PC that drove the robot): Lab 8 (controllers.lab8_point_offset), pure
pursuit (pure_pursuit.pure_pursuit), one reference lookup (reference.Reference.sample), the 8
look-ahead lookups an RL policy needs, and a residual / pure RL policy step (rl_policy.Policy:
observation + 2 x 256 tanh MLP + command). Median of 7 repeats of 2,000 calls each, in
microseconds, to compare with the 50 ms control period.
Run time: about 10 seconds.
Out: .cache/out/compute_cost.csv
"""
import sys

sys.dont_write_bytecode = True
import platform  # noqa: E402
import timeit  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

sys.path.insert(0, str(C.PKG))
from tb3_tracking import pure_pursuit as PPC  # noqa: E402
from tb3_tracking import rl_policy as RP  # noqa: E402
from tb3_tracking.controllers import lab8_point_offset  # noqa: E402
from tb3_tracking.reference import Reference  # noqa: E402

ref = Reference(C.TRAJ / "star.npz", center_l=C.L)
ref.set_origin((0.1, 0.0, 0.0))
pose = (0.01, 0.02, 0.1)
t = 12.3
r = ref.sample(t)[0]
c_now, c_ahead = ref.sample(t, center=True)[0], ref.sample(t + 0.4, center=True)[0]
rows = np.array([ref.sample(t + k * RP.DT)[0] for k in RP.LOOKAHEAD])
res = RP.Policy(C.POLICY["rl_lab8_smo"])
pure = RP.Policy(C.POLICY["rl_pure"])
bc = lab8_point_offset(pose, r, 1.0, 1.0, C.L, w_max=2.0)
cases = {
    "Lab 8 command (lab8_point_offset)": lambda: lab8_point_offset(pose, r, 1.0, 1.0, C.L, w_max=2.0),
    "pure pursuit command (pure_pursuit)": lambda: PPC.pure_pursuit(pose, c_now, c_ahead, 4.0, w_max=2.0),
    "one reference lookup (Reference.sample)": lambda: ref.sample(t),
    "8 look-ahead lookups for an RL policy": lambda: [ref.sample(t + k * RP.DT) for k in RP.LOOKAHEAD],
    "residual RL policy step (observe + MLP + command)": lambda: res(pose, rows, base_cmd=bc),
    "pure RL policy step (observe + MLP + command)": lambda: pure(pose, rows),
}
N, REP = 2000, 7
out = []
for name, f in cases.items():
    times = timeit.repeat(f, number=N, repeat=REP)
    us = float(np.median(times) / N * 1e6)
    out.append(dict(component=name, us_per_call=us, share_of_50ms_pct=us / 50000 * 100))
cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), platform.processor()) \
    if platform.system() == "Linux" else platform.processor()
O = pd.DataFrame(out)
O["machine"] = cpu
O["python"] = platform.python_version()
O["numpy"] = np.__version__
O.to_csv(C.OUT / "compute_cost.csv", index=False, float_format="%.8g")
print(O.to_string())
