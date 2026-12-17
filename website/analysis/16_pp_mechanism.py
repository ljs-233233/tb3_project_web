"""Why does Lab 8 track better than the team's pure pursuit? Ideal-unicycle analyses with the ROS
node's own controller functions (counterfactual experiments computed for this website).

Unicycle = NumPy copy of sim/tb3sim/sim.py Unicycle (wheel clip 6.9 rad/s, midpoint heading,
dt 0.05 s), as presentation/figures/fig_explain.py simulate(). Controllers: Lab 8
(controllers.lab8_point_offset, k = 1, l = 0.10 m) and pure pursuit (pure_pursuit.pure_pursuit,
tau 0.4 s, kv 4 /s, lookahead floor 0.05 m) from ros2_ws/src/tb3_tracking. Gathers the exploratory
analyses done while preparing the site (pp_vs_lab8, pp_corner, err_dynamics, ldmin, per_family).

Out (.cache/out/):
  pp_ideal_paths.csv     per path and controller: RMS, max, along/cross/contour split, time lag, limits,
                         and pure pursuit internals (lookahead distance, regulated speed, centre reversing)
  pp_corner_trace.csv    the half star's worst tip, 22-31 s: both controllers' commands and errors
  pp_corner_summary.csv  corner windows, regulated steps, share of the squared error near the tips
  pp_ablation_ideal.csv  per path: Lab 8 / PP as built, PP tuned, no wheel cap, Lab 8 k = 8, 1-step delay
  pp_lookahead_floor.csv per path (+ 50 tuning paths): PP with lookahead floor 5 / 2.05 / 0.1 cm vs Lab 8
  pp_families.csv        50 tuning paths (tune_rl.py's set, rebuilt in memory) by path family
  err_dynamics.csv       how fast each controller removes a 5 cm offset / a 20 deg heading error
Run time: about 20 seconds.
"""
import sys

sys.dont_write_bytecode = True
import math  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

sys.path.insert(0, str(C.PKG))
sys.path.insert(0, str(C.SIM))
from tb3_tracking.controllers import lab8_point_offset  # noqa: E402
from tb3_tracking import pure_pursuit as PPC  # noqa: E402
from tb3sim import dataset  # noqa: E402

DT, L, HT, WR = 0.05, 0.10, 0.08, 0.033
TUNED_PP = dict(tau=0.31708019789032704, kv=12.737225759981074, ld_min=0.020482094088449924)  # results/tuned_classical.json


def load(name):
    return np.load(C.TRAJ / f"{name}.npz")["ref"].astype(float)


def simulate(ref, ctrl, settle=3.0, wheel_max=6.9, start=(-L, 0.0, 0.0), tau=PPC.TAU, kv=PPC.KV, ld_min=PPC.LD_MIN,
             k=1.0, delay=0):
    Lr = len(ref)
    T = Lr + int(round(settle / DT))
    R = np.zeros((T, 6)); R[:Lr] = ref; R[Lr:, :2] = ref[-1, :2]; R[Lr:, 4] = ref[-1, 4]
    Cc = PPC.center_reference(R, L, DT, np.array(Lr))
    st = np.array(start, float)
    poses, cmds, extra = np.zeros((T, 3)), np.zeros((T, 2)), []
    queue = [(0.0, 0.0)] * delay
    ntau = int(round(tau / DT))
    for t in range(T):
        poses[t] = st
        if ctrl == "lab8":
            v, w = lab8_point_offset(tuple(st), R[t], k, k, L, w_max=2.0)
            extra.append((np.nan,) * 6)
        else:
            c_now, c_ah = Cc[t], Cc[min(t + ntau, T - 1)]
            v, w = PPC.pure_pursuit(st, c_now, c_ah, kv, w_max=2.0, ld_min=ld_min)
            # diagnostics: unregulated speed, regulation bound, Ld, 'ahead'
            x, y, th = st
            c, s = math.cos(th), math.sin(th)
            dx, dy = c_ah[0] - x, c_ah[1] - y
            xb, yb = c * dx + s * dy, -s * dx + c * dy
            Ld = math.hypot(xb, yb)
            kap = 2 * yb / max(Ld * Ld, ld_min ** 2)
            ahead = c * (c_now[0] - x) + s * (c_now[1] - y)
            vref = math.cos(c_now[4]) * c_now[2] + math.sin(c_now[4]) * c_now[3]
            v_unreg = float(np.clip(vref + kv * ahead, -0.22, 0.22))
            extra.append((Ld, kap, ahead, vref, v_unreg, 2.0 / max(abs(kap), 1e-6)))
        cmds[t] = v, w
        queue.append((v, w)); v, w = queue.pop(0)
        wl, wr = np.clip([(v - w * HT) / WR, (v + w * HT) / WR], -wheel_max, wheel_max)
        va, wa = WR * (wl + wr) / 2, WR * (wr - wl) / (2 * HT)
        thm = st[2] + 0.5 * wa * DT
        st = st + DT * np.array([va * math.cos(thm), va * math.sin(thm), wa])
    pt = poses[:, :2] + L * np.column_stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])])
    e = pt[:Lr] - R[:Lr, :2]
    return dict(poses=poses, pt=pt, e=e, err=np.hypot(*e.T), cmds=cmds, C=Cc, R=R, Lr=Lr, extra=np.array(extra))


def ref_dir(R):
    """unit direction of motion of the point reference (velocity; heading where it is ~0)."""
    vx, vy = R[:, 2], R[:, 3]
    sp = np.hypot(vx, vy)
    th = np.where(sp > 1e-3, np.arctan2(vy, vx), R[:, 4])
    return np.column_stack([np.cos(th), np.sin(th)]), sp


def contour(pt, ref):
    d = np.linalg.norm(pt[:, None, :] - ref[None, :, :2], axis=-1)
    return d.min(1)


def time_lag(pt, ref, win=60):
    """for each step: reference time (within +-win steps) whose position is nearest; lag = t - t_near (s)."""
    n = len(ref)
    lag = np.zeros(len(pt))
    for i in range(len(pt)):
        a, b = max(0, i - win), min(n, i + win + 1)
        j = a + int(np.argmin(np.linalg.norm(ref[a:b, :2] - pt[i], axis=1)))
        lag[i] = (i - j) * DT
    return lag


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def rms_cm(s):
    return 100 * rms(s["err"])


# ------------------------------------------------------------------ 1 decomposition per path (pp_vs_lab8.py)
rows = []
names = ["eight", "sine", "spiral", "star", "star_round", "sine_slow", "spiral_slow", "star_slow", "star_round_slow"]
for n in names:
    ref = load(n)
    for c in ("lab8", "pp"):
        s = simulate(ref, c)
        Lr = s["Lr"]
        u, sp = ref_dir(ref)
        along = np.sum(s["e"] * u, 1)            # + = point ahead of the reference
        cross = u[:, 0] * s["e"][:, 1] - u[:, 1] * s["e"][:, 0]   # + = point to the left of the direction of motion
        cont = contour(s["pt"][:Lr], ref)
        lag = time_lag(s["pt"][:Lr], ref)
        v, w = s["cmds"][:Lr, 0], s["cmds"][:Lr, 1]
        r = dict(path=n, ckey=c, rms_cm=100 * rms(s["err"]), max_cm=100 * float(s["err"].max()),
                 t_max_s=float(np.argmax(s["err"]) * DT),
                 along_rms_cm=100 * rms(along), cross_rms_cm=100 * rms(cross), contour_rms_cm=100 * rms(cont),
                 along_mean_cm=100 * float(np.mean(along)), along_share=float(np.mean(along ** 2) / np.mean(s["err"] ** 2)),
                 lag_median_s=float(np.median(lag)), lag_p95_s=float(np.percentile(lag, 95)),
                 v_cap_pct=100 * float(np.mean(np.abs(v) >= 0.2199)), w_cap_pct=100 * float(np.mean(np.abs(w) >= 1.9999)),
                 v_neg_pct=100 * float(np.mean(v < -1e-4)),
                 jitter=float(np.mean(np.abs(np.diff(w)))),
                 ref_speed_max=float(sp.max()))
        if c == "pp":
            ex = s["extra"][:Lr]
            Ld, kap, ahead, vref, vun, vbound = ex.T
            reg = np.abs(vun) > vbound + 1e-9
            Cc = s["C"][:Lr]
            vc = Cc[:, 2] * np.cos(Cc[:, 4]) + Cc[:, 3] * np.sin(Cc[:, 4])
            cerr = np.hypot(s["poses"][:Lr, 0] - Cc[:, 0], s["poses"][:Lr, 1] - Cc[:, 1])
            herr = np.angle(np.exp(1j * (s["poses"][:Lr, 2] - Cc[:, 4])))
            r.update(Ld_median_cm=100 * float(np.median(Ld)), Ld_p10_cm=100 * float(np.percentile(Ld, 10)),
                     Ld_p90_cm=100 * float(np.percentile(Ld, 90)), Ld_below_5cm_pct=100 * float(np.mean(Ld < 0.05)),
                     regulated_pct=100 * float(np.mean(reg)), centre_backs_up_pct=100 * float(np.mean(vc < 0)),
                     behind_rms_cm=100 * rms(ahead), behind_max_cm=100 * float(np.max(ahead)),
                     centre_err_rms_cm=100 * rms(cerr), heading_err_rms_deg=float(np.degrees(rms(herr))))
        rows.append(r)
pd.DataFrame(rows).to_csv(C.OUT / "pp_ideal_paths.csv", index=False, float_format="%.8g")

# ------------------------------------------------------------------ 2 the half star's worst tip (pp_corner.py)
ref = load("star")
pp = simulate(ref, "pp")
lab = simulate(ref, "lab8")
Ld, kap, ahead, vref, vun, vbound = pp["extra"].T
Cc = pp["C"]
vc = Cc[:, 2] * np.cos(Cc[:, 4]) + Cc[:, 3] * np.sin(Cc[:, 4])
sp = np.hypot(ref[:, 2], ref[:, 3])
tr = []
for i in range(int(22.0 / DT), int(31.0 / DT) + 1, 5):
    tr.append(dict(t_s=i * DT, ref_point_speed=sp[i], centre_ref_speed=vc[i], pp_v=pp["cmds"][i, 0], pp_w=pp["cmds"][i, 1],
                   pp_speed_regulated=int(abs(vun[i]) > vbound[i] + 1e-9), pp_centre_behind_cm=100 * ahead[i],
                   pp_lookahead_cm=100 * Ld[i], pp_err_cm=100 * pp["err"][i], lab8_v=lab["cmds"][i, 0],
                   lab8_w=lab["cmds"][i, 1], lab8_err_cm=100 * lab["err"][i]))
pd.DataFrame(tr).to_csv(C.OUT / "pp_corner_trace.csv", index=False, float_format="%.8g")
corner = sp < 0.02          # sharp corners: the point reference nearly stops
idx = np.where(corner)[0]
groups = [g for g in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(g)]
Lr = len(ref)
reg = (np.abs(vun) > vbound + 1e-9)[:Lr]
after = np.zeros(Lr, bool)
for g in groups:
    after[g[0]: min(Lr, g[-1] + int(4.0 / DT))] = True
e2, e2l = pp["err"] ** 2, lab["err"] ** 2
summ = [dict(statistic="sharp corners (point reference speed < 2 cm/s), half star", value=len(groups),
             note="; ".join(f"{g[0] * DT:.2f}-{g[-1] * DT:.2f} s" for g in groups)),
        dict(statistic="pure pursuit steps with the curvature speed rule active, % of the half star", value=100 * reg.mean(), note=""),
        dict(statistic="share of pure pursuit's squared error in the corner windows + 4 s, %", value=100 * e2[after].sum() / e2.sum(),
             note=f"these windows are {100 * after.mean():.1f}% of the time"),
        dict(statistic="share of Lab 8's squared error in the same windows, %", value=100 * e2l[after].sum() / e2l.sum(), note=""),
        dict(statistic="reference speed of the tracked point on the half star's legs, m/s", value=float(np.max(sp)),
             note="pure pursuit's command limit is 0.22 m/s")]
pd.DataFrame(summ).to_csv(C.OUT / "pp_corner_summary.csv", index=False, float_format="%.8g")

# ------------------------------------------------------------------ 3 ablations on the ideal unicycle (pp_corner.py)
ab = []
for name in ("star", "star_round", "sine", "eight", "spiral"):
    r = load(name)
    variants = {"Lab 8 (as built)": simulate(r, "lab8"), "PP (as built)": simulate(r, "pp"),
                "PP tuned (tau 0.317 s, kv 12.7 /s, floor 2.05 cm)": simulate(r, "pp", **TUNED_PP),
                "Lab 8, no wheel cap": simulate(r, "lab8", wheel_max=1e3),
                "PP, no wheel cap": simulate(r, "pp", wheel_max=1e3),
                "Lab 8, k = 8": simulate(r, "lab8", k=8.0),
                "Lab 8, 1-step (50 ms) delay": simulate(r, "lab8", delay=1),
                "PP, 1-step (50 ms) delay": simulate(r, "pp", delay=1)}
    for vname, s in variants.items():
        ab.append(dict(path=name, variant=vname, rms_cm=rms_cm(s), max_cm=100 * float(s["err"].max())))
pd.DataFrame(ab).to_csv(C.OUT / "pp_ablation_ideal.csv", index=False, float_format="%.8g")

# ------------------------------------------------------------------ 4 the 5 cm lookahead floor (ldmin.py)
lf = []
for n in names:
    r = load(n)
    s = simulate(r, "pp")
    lf.append(dict(path=n, Ld_below_5cm_pct=100 * float(np.mean(s["extra"][:s["Lr"], 0] < 0.05)),
                   pp_floor_5cm=rms_cm(s), pp_floor_2cm=rms_cm(simulate(r, "pp", ld_min=0.0205)),
                   pp_floor_0p1cm=rms_cm(simulate(r, "pp", ld_min=0.001)), lab8=rms_cm(simulate(r, "lab8"))))
TUNE50 = dataset.make_set(5, 8000, t_max=60.0)          # tune_rl.py's 50 tuning paths (dataset.make_bank cache not used)
fam_rows, acc = [], {k: [] for k in ("below", "pp05", "pp02", "pp001", "lab8")}
for fam, traj in TUNE50:
    t = traj.astype(float)
    s8, sp_, s2, s01 = simulate(t, "lab8"), simulate(t, "pp"), simulate(t, "pp", ld_min=0.0205), simulate(t, "pp", ld_min=0.001)
    Lr = sp_["Lr"]
    v, w = sp_["cmds"][:Lr, 0], sp_["cmds"][:Lr, 1]
    Cc = sp_["C"][:Lr]
    vcen = Cc[:, 2] * np.cos(Cc[:, 4]) + Cc[:, 3] * np.sin(Cc[:, 4])
    acc["below"].append(100 * np.mean(sp_["extra"][:Lr, 0] < 0.05))
    acc["pp05"].append(rms_cm(sp_)); acc["pp02"].append(rms_cm(s2)); acc["pp001"].append(rms_cm(s01)); acc["lab8"].append(rms_cm(s8))
    fam_rows.append(dict(family=fam, group="smooth" if fam in dataset.GROUPS["smooth"] else "corners",
                         lab8=rms_cm(s8), pp=rms_cm(sp_), pp_floor_2cm=rms_cm(s2),
                         pp_v_cap_pct=100 * float(np.mean(np.abs(v) >= 0.2199)),
                         pp_w_cap_pct=100 * float(np.mean(np.abs(w) >= 1.9999)),
                         centre_backs_up_pct=100 * float(np.mean(vcen < 0))))
lf.append(dict(path="50 tuning paths (mean)", Ld_below_5cm_pct=np.mean(acc["below"]), pp_floor_5cm=np.mean(acc["pp05"]),
               pp_floor_2cm=np.mean(acc["pp02"]), pp_floor_0p1cm=np.mean(acc["pp001"]), lab8=np.mean(acc["lab8"])))
pd.DataFrame(lf).to_csv(C.OUT / "pp_lookahead_floor.csv", index=False, float_format="%.8g")

# ------------------------------------------------------------------ 5 per family on the 50 tuning paths (per_family.py)
F = pd.DataFrame(fam_rows)
G = F.groupby(["family", "group"], sort=False).mean(numeric_only=True).reset_index()
G["paths"] = F.groupby("family", sort=False).size().values
G["pp_over_lab8"] = G.pp / G.lab8
G["pp_worse_paths"] = F.assign(w=F.pp > F.lab8).groupby("family", sort=False).w.sum().values
extra = []
for grp, gg in [("all", F)] + list(F.groupby("group", sort=False)):
    extra.append(dict(family=f"all {grp}" if grp != "all" else "all 50", group=grp, lab8=gg.lab8.mean(), pp=gg.pp.mean(),
                      pp_floor_2cm=gg.pp_floor_2cm.mean(), pp_v_cap_pct=gg.pp_v_cap_pct.mean(),
                      pp_w_cap_pct=gg.pp_w_cap_pct.mean(), centre_backs_up_pct=gg.centre_backs_up_pct.mean(),
                      paths=len(gg), pp_over_lab8=gg.pp.mean() / gg.lab8.mean(), pp_worse_paths=int((gg.pp > gg.lab8).sum())))
G = pd.concat([G, pd.DataFrame(extra)], ignore_index=True)
G.to_csv(C.OUT / "pp_families.csv", index=False, float_format="%.8g")

# ------------------------------------------------------------------ 6 error dynamics (err_dynamics.py)
T = int(12 / DT)
v0 = 0.15
ref = np.zeros((T, 6)); ref[:, 0] = v0 * DT * np.arange(T); ref[:, 2] = v0
ed = []
for name, start in (("point 5 cm to the side", (-L, 0.05, 0.0)), ("point 5 cm behind", (-L - 0.05, 0.0, 0.0)),
                    ("heading +20 deg, point on the path", (-L * math.cos(math.radians(20)), -L * math.sin(math.radians(20)),
                                                            math.radians(20)))):
    for c in ("lab8", "pp"):
        s = simulate(ref, c, settle=0.0, start=start)
        e = s["err"]
        e0 = e[0]
        row = dict(case=name, ckey=c, e0_cm=100 * e0, peak_cm=100 * e.max())
        if e0 > 1e-6:
            for t in (0.5, 1.0, 2.0, 3.0):
                row[f"ratio_at_{t:g}s"] = e[int(round(t / DT))] / e0
            i10 = int(np.argmax(e < 0.1 * e0)) if np.any(e < 0.1 * e0) else -1
            row["t_to_10pct_s"] = i10 * DT if i10 >= 0 else np.nan
        ed.append(row)
pd.DataFrame(ed).to_csv(C.OUT / "err_dynamics.csv", index=False, float_format="%.8g")
P_ = pd.DataFrame(rows).set_index(["path", "ckey"])
print("half star, ideal: Lab 8 %.2f cm, PP %.2f cm; PP centre reverses %.1f%% of the time; PP falls up to %.1f cm behind"
      % (P_.loc[("star", "lab8"), "rms_cm"], P_.loc[("star", "pp"), "rms_cm"], P_.loc[("star", "pp"), "centre_backs_up_pct"],
         P_.loc[("star", "pp"), "behind_max_cm"]))
print(pd.DataFrame(lf).round(3).to_string())
print(G.round(3).to_string())
print(pd.DataFrame(ed).round(3).to_string())
