"""Shared helpers for our analysis of the run logs and simulators.

We wrote these scripts specifically for our project website. They
only READ the repository (runs/, trajectories/, policies/, results/, presentation/, git history)
and write to website/analysis/.cache/ (intermediate results), docs/data/ (published CSVs),
website/partials/tables/ (HTML tables), website/data/ (canonical numbers) and
website/pages/data.html.

Run every script with `python -B` from anywhere (paths are relative to this file); run_all.py
runs them all in order. Byte-code caching is switched off below so that importing the team's
modules never writes __pycache__ folders into the repository.

Run labels (environment, floor, physical path, speed, controller key with the RL policy version)
follow presentation/figures/fig_real.py (shape_of, path_of, UNEVEN_BY_IMU, FLOOR_UNCERTAIN) and
presentation/figures/style.py (controller_meta, RETRAIN_CUTOFF); 01_run_metrics.py checks them
against presentation/data/real_runs.csv and 14_policy_replay.py against the logged commands.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True          # never write __pycache__ into the team's folders

import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal  # noqa: E402

HERE = Path(__file__).resolve().parent            # website/analysis
ROOT = HERE.parents[1]                            # the repository
RUNS = ROOT / "runs"
TRAJ = ROOT / "trajectories"
PKG = ROOT / "ros2_ws" / "src" / "tb3_tracking"   # the ROS 2 package (its NumPy controller code)
SIM = ROOT / "sim"                                # the team's simulator (tb3sim)
CACHE = HERE / ".cache"                           # git-ignored: extracted policies, intermediate results
OUT = CACHE / "out"
POLDIR = CACHE / "policies"
INPUTS = HERE / "inputs"
DOCS_DATA = ROOT / "docs" / "data"                # published CSVs
TABLES = HERE.parent / "partials" / "tables"      # generated HTML tables
NUMBERS = HERE.parent / "data"                    # numbers.json / numbers.md
for _d in (OUT, POLDIR):
    _d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "presentation" / "figures"))
import style as S  # noqa: E402  (the team's deck style: controller_meta, RETRAIN_CUTOFF, FAMILIES)

L = 0.10                 # tracked point ahead of the axle (track.py offset_l, rl_policy.L_POINT)
HALF_TRACK = 0.08        # sim/tb3sim/sim.py HALF_TRACK
V_MAX, W_MAX = 0.22, 2.0
REAL_WHEEL = 0.19        # sim/tune_classical.py:64 "measured on the real robot"
DT = 0.05                # track.py CONTROL_PERIOD

FOLDERS = ["gazebo", "real", "slower_real", "slow_uneven", "ros"]
RETRAIN_CUTOFF = S.RETRAIN_CUTOFF                         # 2026-12-09 12:34 (merge 338e6a2), style.py:90
GAZEBO_DATE = "2026-11-24"                                # runs/gazebo has no time stamps; commit 9198585
UNEVEN_BY_IMU = {"star_slow_lab8_20261209-202305"}         # fig_real.py:41
FLOOR_UNCERTAIN = {"sine_slow_lab8_20261208-153502", "sine_slow_lab8_20261208-153617",
                   "sine_slow_lab8_20261208-153730"}        # fig_real.py:46-47
SLOW = ["sine_slow", "spiral_slow", "star_slow", "star_round_slow"]
NOMINAL = ["eight", "sine", "spiral", "star_full", "star", "star_round"]

# ----------------------------------------------------------------- names (the deck's, presentation/figures/style.py)
# Controller key = logged controller name with the RL policy version resolved (fig_real.py ckey_of).
# Names as in our repository (README.md, policies/*.npz). The ten controllers of the comparison keep the
# repository's own names; the earlier policy versions that the comparison leaves out get a bracketed note.
SHORT = {"lab8": "lab8", "lab8_tuned": "lab8_tuned", "pp": "pp", "pp_tuned": "pp_tuned", "rl_pure": "rl_pure",
         "rl_lab8_v1": "rl_lab8 (first version)", "rl_lab8_dec9": "rl_lab8", "rl_lab8_v2": "rl_lab8_v2",
         "rl_lab8_op": "rl_lab8_op", "rl_lab8_smo": "rl_lab8_smo", "rl_lab8_v5": "rl_lab8_v5",
         "rl_pp_v1": "rl_pp (first version)", "rl_pp_dec9": "rl_pp", "rl_pp_op": "rl_pp_op", "rl_pp_smo": "rl_pp_smo",
         "rl_pp_v5": "rl_pp_v5"}
LONG = {"lab8": "Lab 8 point-offset controller, gain k = 1", "lab8_tuned": "Lab 8 with Optuna-tuned gains",
        "pp": "Pure pursuit, adapted to timed paths", "pp_tuned": "Pure pursuit with Optuna-tuned settings",
        "rl_pure": "Pure RL (network outputs v and \u03c9 directly; not part of the comparison)",
        "rl_lab8_v1": "Residual RL on Lab 8, first version (replaced by rl_lab8; not part of the comparison)",
        "rl_lab8_dec9": "Residual RL on Lab 8, hand-set band \u00b10.05 m/s / \u00b10.5 rad/s",
        "rl_lab8_v2": "Residual RL on Lab 8, narrow band (not part of the comparison)",
        "rl_lab8_op": "Residual RL on Lab 8, settings chosen by Optuna",
        "rl_lab8_smo": "Residual RL on Lab 8, trained on late poses (smooth)",
        "rl_lab8_v5": "Residual RL on Lab 8, terrain-trained (simulation only)",
        "rl_pp_v1": "Residual RL on pure pursuit, first version (replaced by rl_pp; not part of the comparison)",
        "rl_pp_dec9": "Residual RL on pure pursuit, hand-set band \u00b10.05 m/s / \u00b10.5 rad/s",
        "rl_pp_op": "Residual RL on pure pursuit, settings chosen by Optuna",
        "rl_pp_smo": "Residual RL on pure pursuit, trained on late poses (smooth)",
        "rl_pp_v5": "Residual RL on pure pursuit, terrain-trained (simulation only)"}
# the ten controllers the site compares (every one drove the slow paths on the robot)
TEN = ["lab8", "lab8_tuned", "pp", "pp_tuned", "rl_lab8_dec9", "rl_lab8_op", "rl_lab8_smo", "rl_pp_dec9",
       "rl_pp_op", "rl_pp_smo"]
LABEL = SHORT
FAMILY_LABEL = {"lab8": "Lab 8", "pp": "Pure pursuit", "rl_lab8": "RL on Lab 8", "rl_pp": "RL on pure pursuit",
                "rl": "Pure RL"}
# family order and variant order of the team's deck (style.py FAMILY_ORDER, VARIANTS)
ORDER = ["lab8", "lab8_tuned", "pp", "pp_tuned", "rl_lab8_v1", "rl_lab8_dec9", "rl_lab8_v2", "rl_lab8_op",
         "rl_lab8_smo", "rl_lab8_v5", "rl_pp_v1", "rl_pp_dec9", "rl_pp_op", "rl_pp_smo", "rl_pp_v5", "rl_pure"]
# controllers whose real slow-path turn command chatters (median jitter >= 0.09 rad/s per step; checked
# in 10_jitter_effects.py); the others stay <= 0.06
SMOOTH = ["lab8", "pp", "rl_lab8_smo", "rl_pp_smo"]


def family_of(ckey: str) -> str:
    if ckey == "rl_pure":
        return "rl"
    if ckey.startswith("rl_lab8"):
        return "rl_lab8"
    if ckey.startswith("rl_pp"):
        return "rl_pp"
    return "lab8" if ckey.startswith("lab8") else "pp"


# ----------------------------------------------------------------- policy files (from git history)
# key: (commit, path in that commit, git blob id). Every file is taken from a fixed commit with
# `git show` (read-only), so later changes to policies/ do not change these results.
POLICY_SPECS = {
    "rl_pure": ("3f2d25d", "policies/rl_pure.npz", "c0a9a14d5d040bbe104f9e4116eb98e33119f46c"),
    "rl_lab8_v1": ("6c32ea0", "policies/rl_lab8.npz", "c68fba38372f066cce245c85b061ab604bb88e1c"),
    "rl_pp_v1": ("6c32ea0", "policies/rl_pp.npz", "d5d8f96158408dda80d55311f9821e5a7d9dfaa2"),
    "rl_lab8_v2": ("55e8085", "policies/rl_lab8_v2.npz", "c8145559bb7425d125d47b5c55cc6ac1bfecc62a"),
    "rl_lab8_op": ("55e8085", "policies/rl_lab8_v3.npz", "362eda635beef9ae8b221886cefb73d3939075de"),
    "rl_pp_op": ("55e8085", "policies/rl_pp_v3.npz", "27de761643a6a7012e79225ef7ddfb9aa9b6209a"),
    "rl_lab8_smo": ("55e8085", "policies/rl_lab8_v4.npz", "e2f9162320770fddb329939716dcab5234d13bf2"),
    "rl_pp_smo": ("55e8085", "policies/rl_pp_v4.npz", "911b058a715b17a0c3c1cbb146165eff1ede68a3"),
    "rl_lab8_dec9": ("338e6a2", "policies/rl_lab8.npz", "b6349e8245aa8f8d3dada7c2905d2884b65ce14e"),
    "rl_pp_dec9": ("338e6a2", "policies/rl_pp.npz", "c380b8b5104bf0c86bbedd81ba3a23a9d8dab9e1"),
    "rl_lab8_v5": ("6883d7d", "policies/rl_lab8_v5.npz", "35b1142829597db2409b01d4b92d2d15ac678c13"),
    "rl_pp_v5": ("3a6df86", "policies/rl_pp_v5.npz", "8113cedc742a7d1c03a55fa64d77a342ca445f91"),
}


def git(*args) -> bytes:
    """Run a read-only git command in the repository."""
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def policy_path(key: str) -> Path:
    """Path of the policy file of controller key `key` (extracted from git into .cache/policies/)."""
    commit, path, blob = POLICY_SPECS[key]
    out = POLDIR / f"{key}.npz"
    spec = f"{commit}:{path}"
    have = git("rev-parse", spec).decode().strip()
    assert have == blob, f"{spec} is blob {have}, expected {blob}"
    if not out.exists() or git("hash-object", str(out)).decode().strip() != have:
        out.write_bytes(git("show", spec))
    return out


def policy_blob(key: str) -> str:
    commit, path, _ = POLICY_SPECS[key]
    return git("rev-parse", f"{commit}:{path}").decode().strip()


class _PolicyPaths(dict):
    def __missing__(self, key):
        p = policy_path(key)
        self[key] = p
        return p


POLICY = _PolicyPaths()       # POLICY[key] -> path (extracted on first use)


# ----------------------------------------------------------------- classification
def parse_time(run_id: str):
    try:
        return datetime.strptime(run_id.rsplit("_", 1)[-1], "%Y%m%d-%H%M%S")
    except ValueError:
        return None


def shape_of(traj: str, ref_s: float):
    """(shape, speed, star size) of a logged trajectory name (fig_real.py shape_of)."""
    if traj == "figure8_004":                  # Nov 19 name of `eight` (commit 1f13831; identical path)
        return "eight", "nominal", "NA"
    if traj == "random_004":                   # Nov 19 name of the full-size star (= star_full)
        return "star", "nominal", "full"
    speed = "slow" if traj.endswith("_slow") else "nominal"
    base = traj[:-5] if speed == "slow" else traj
    if base == "star":
        size = "full" if ref_s > 60 and speed == "nominal" else "half"
    elif base == "star_round":
        size = "half"
    elif base == "star_full":
        base, size = "star", "full"
    else:
        size = "NA"
    return base, speed, size


def path_of(shape, speed, size):
    """Physical path id: same shape, size and timing = same reference (fig_real.py path_of)."""
    return shape + ("_full" if size == "full" else "") + ("_slow" if speed == "slow" else "")


def traj_file_of(path: str) -> Path:
    """physical path id -> trajectories/<file>.npz"""
    return TRAJ / f"{path}.npz"


def ckey_of(controller: str, when) -> str:
    """Controller key with the RL policy version resolved, from the team's style.controller_meta
    (rl_lab8 / rl_pp logged before RETRAIN_CUTOFF = v1, after = the Dec 9 retrain)."""
    meta = S.controller_meta(controller, when)
    fam, var = meta["family"], meta["variant"]
    if fam in ("lab8", "pp"):
        return fam + ("_tuned" if var == "tuned" else "")
    if fam == "rl":
        return "rl_pure"
    return fam + {"v1": "_v1", "handset": "_dec9", "v2": "_v2", "op": "_op", "smo": "_smo",
                  "v5": "_v5"}.get(var, "_" + var)


def session_of(env: str, when, speed: str) -> str:
    if env == "gazebo":
        return "Gazebo Nov 24"
    d = f"{when:%b} {when.day}"
    if d == "Dec 8":
        return "Dec 8 " + ("slow" if speed == "slow" else "nominal")
    if d == "Dec 9":
        return "Dec 9 " + ("uneven" if env == "real_uneven" else "flat")
    return d


def classify(folder: str, run_id: str, js: dict) -> dict:
    when = parse_time(run_id)
    ref_s = float(js["ref_duration_s"])
    shape, speed, size = shape_of(js["trajectory"], ref_s)
    if folder == "gazebo":
        env, floor = "gazebo", "sim"
    elif folder == "slow_uneven" or run_id in UNEVEN_BY_IMU:
        env, floor = "real_uneven", "uneven"
    else:                                  # runs/ros = Nov 19 real robot (fig_real.py calls it ros_early)
        env, floor = "real_flat", ("flat-uncertain" if run_id in FLOOR_UNCERTAIN else "flat")
    ck = ckey_of(js["controller"], when)
    return dict(folder=folder, run_id=run_id, when=when, env=env, floor=floor, speed=speed, shape=shape,
                size=size, path=path_of(shape, speed, size), controller=js["controller"], ckey=ck,
                family=family_of(ck), label=SHORT[ck], ref_s=ref_s, end_reason=js["end_reason"],
                rms_logged=js["offset_point_rms_err_cm"], floor_uncertain=run_id in FLOOR_UNCERTAIN,
                session=session_of(env, when, speed))


def all_runs():
    """[(folder, run_id, csv_path, json dict)] for the 181 logged runs."""
    out = []
    for folder in FOLDERS:
        for j in sorted((RUNS / folder).glob("*.json")):
            out.append((folder, j.stem, j.with_suffix(".csv"), json.loads(j.read_text())))
    return out


# ----------------------------------------------------------------- loading
def load_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["px"] = df.x + L * np.cos(df.theta)
    df["py"] = df.y + L * np.sin(df.theta)
    df["err"] = np.hypot(df.px - df.x_d, df.py - df.y_d)
    return df


def applied_commands(df: pd.DataFrame, gazebo: bool):
    """Commands that actually drove the robot, one per control instant, and their times.
    Real robot: every logged row (20 Hz). Gazebo: /clock moves in 0.1 s jumps and the 20 Hz
    timer fires twice per jump (2 rows per stamp, verified for all 20 logs); the second
    command of each pair is the one in force for the next 0.1 s (sim/tune_rl.py paired_rollout)."""
    if not gazebo:
        return df.reset_index(drop=True)
    last = df.groupby(np.round(df.t.values, 6), sort=True).tail(1)
    return last.reset_index(drop=True)


def load_traj(name: str):
    d = np.load(TRAJ / f"{name}.npz")
    return d["ref"].astype(float), float(d["dt"])


# ----------------------------------------------------------------- metrics
def _psd_share(w, fs, f_lo, f_hi=None):
    """Share of the variance of w (mean removed) between f_lo and f_hi (default Nyquist),
    and the RMS amplitude (rad/s) of that band. Welch, Hann, 3.2 s segments, 50% overlap."""
    w = np.asarray(w, float)
    w = w - w.mean()
    n = len(w)
    nper = int(round(3.2 * fs))
    if n < nper:
        nper = n
    f, p = signal.welch(w, fs=fs, nperseg=nper, noverlap=nper // 2, detrend="constant")
    f_hi = fs / 2 if f_hi is None else f_hi
    df_ = f[1] - f[0]
    tot = p.sum() * df_
    band = p[(f >= f_lo) & (f <= f_hi + 1e-9)].sum() * df_
    return (band / tot if tot > 0 else np.nan), math.sqrt(max(band, 0.0))


def _peak_freq(w, fs, f_lo=0.3):
    """Frequency (Hz) of the largest Welch PSD peak of w above f_lo (the oscillation, if any)."""
    w = np.asarray(w, float) - np.mean(w)
    nper = min(len(w), int(round(6.4 * fs)))
    f, p = signal.welch(w, fs=fs, nperseg=nper, noverlap=nper // 2, detrend="linear")
    k = f >= f_lo
    return float(f[k][np.argmax(p[k])])


def reversals(x, dead):
    """Number of sign reversals of x with hysteresis: counts a reversal each time x goes from
    > +dead to < -dead or back (values inside the dead band keep the previous sign)."""
    s = 0
    n = 0
    for v in x:
        if v > dead:
            if s < 0:
                n += 1
            s = 1
        elif v < -dead:
            if s > 0:
                n += 1
            s = -1
    return n


def command_metrics(t, v, w, dt_nom, thd=None, prefix=""):
    """Smoothness / saturation metrics of a command sequence sampled every dt_nom s.

    jit_mean   mean |change of w| per control step (rad/s per step) = the repo's 'jitter'
               (sim/train_rl.py:173, tune_classical.py scores(), fig_real.py build_runs)
    jit_rms    RMS change of w per control step (rad/s per step)
    dwdt_rms   RMS of dw/dt (rad/s^2) = jit_rms / dt
    zz_rate    direction reversals of w (sign changes of dw with |dw| > 0.02 rad/s, hysteresis)
               per second: 'zigzag rate'. A pure alternation at 20 Hz would give 20/s.
    w_rev_rate sign reversals of w itself (hysteresis +-0.1 rad/s) per second
    hf_share   share of the variance of w above 2 Hz (Welch); hf_rms its RMS amplitude, rad/s
    hf25_rms   RMS amplitude of w in 2-5 Hz (comparable between 20 Hz and 10 Hz logs)
    v_lim / w_lim  % of steps with |v| >= 0.2199 m/s / |w| >= 2 - 1e-4 rad/s (track.py:389 test)
    wheel019 / wheel022 % of steps where a commanded wheel rim speed |v -+ 0.08 w| >= 0.19 / 0.22 m/s
    wheel_flip_rate  sign flips of a commanded wheel speed (|v -+ 0.08 w| > 0.01 m/s, hysteresis) per s
    """
    t, v, w = (np.asarray(a, float) for a in (t, v, w))
    dur = max(t[-1] - t[0], dt_nom)
    dw = np.diff(w)
    fs = 1.0 / dt_nom
    out = {}
    out["jit_mean"] = float(np.mean(np.abs(dw)))
    out["jit_rms"] = float(np.sqrt(np.mean(dw ** 2)))
    out["dwdt_rms"] = out["jit_rms"] / dt_nom
    out["zz_rate"] = reversals(np.where(np.abs(dw) > 0.02, dw, 0.0), 0.02) / dur
    out["w_rev_rate"] = reversals(w, 0.1) / dur
    out["hf_share"], out["hf_rms"] = _psd_share(w, fs, 2.0)
    out["hf25_share"], out["hf25_rms"] = _psd_share(w, fs, 2.0, 5.0)
    out["mf_share"], out["mf_rms"] = _psd_share(w, fs, 0.5, 2.0)      # 0.5-2 Hz: slow oscillation band
    out["peak_f"] = _peak_freq(w, fs)
    out["w_std"] = float(np.std(w))
    out["v_lim"] = float(np.mean(np.abs(v) >= 0.2199) * 100)
    out["w_lim"] = float(np.mean(np.abs(w) >= W_MAX - 1e-4) * 100)
    wl, wr = v - HALF_TRACK * w, v + HALF_TRACK * w
    wmax = np.maximum(np.abs(wl), np.abs(wr))
    out["wheel019"] = float(np.mean(wmax >= REAL_WHEEL) * 100)
    out["wheel022"] = float(np.mean(wmax >= 0.22) * 100)
    out["wheel_flip_rate"] = (reversals(wl, 0.01) + reversals(wr, 0.01)) / dur
    if thd is not None:      # the reference's own turn rate, same treatment (baseline)
        thd = np.asarray(thd, float)
        out["ref_w_rev_rate"] = reversals(thd, 0.1) / dur
        out["ref_hf_share"], out["ref_hf_rms"] = _psd_share(thd, fs, 2.0)
        out["ref_jit_mean"] = float(np.mean(np.abs(np.diff(thd))))
    return {prefix + k: v for k, v in out.items()}


def heading_wobble_deg(t, th, win_s=1.0):
    """RMS (deg) of the heading minus its centred moving average over win_s: the visible
    side-to-side wobble of the robot (odometry heading)."""
    th = np.unwrap(np.asarray(th, float))
    n = max(3, int(round(win_s / np.median(np.diff(t)))) | 1)
    k = np.ones(n) / n
    sm = np.convolve(np.pad(th, n // 2, mode="edge"), k, "valid")
    return float(np.degrees(np.sqrt(np.mean((th - sm) ** 2))))


def lateral_wobble_cm(df, dt, win_s=1.0):
    """RMS (cm) of the tracked point's sideways error (robot frame) minus its 1 s moving average."""
    c, s = np.cos(df.theta.values), np.sin(df.theta.values)
    ex, ey = df.x_d.values - df.px.values, df.y_d.values - df.py.values
    lat = -s * ex + c * ey
    n = max(3, int(round(win_s / dt)) | 1)
    k = np.ones(n) / n
    sm = np.convolve(np.pad(lat, n // 2, mode="edge"), k, "valid")
    return float(np.sqrt(np.mean((lat - sm) ** 2)) * 100)


def stale_stats(df, active):
    """Odometry staleness seen by the 20 Hz loop: share of ticks (robot commanded to move,
    |v_cmd| > 0.02 m/s) whose pose equals the previous tick's exactly, and the longest streak."""
    same = (np.diff(df.x.values) == 0) & (np.diff(df.y.values) == 0) & (np.diff(df.theta.values) == 0)
    moving = (np.abs(df.v_cmd.values[1:]) > 0.02) & active[1:]
    streak = best = 0
    for sflag, m in zip(same, moving):
        if sflag and m:
            streak += 1
            best = max(best, streak)
        else:
            streak = 0
    return float(same[moving].mean() * 100) if moving.any() else np.nan, int(best)


def rms(a):
    a = np.asarray(a, float)
    return float(np.sqrt(np.mean(a ** 2)))


def read_out(name: str) -> pd.DataFrame:
    """An intermediate result from .cache/out/ (written by an earlier script)."""
    p = OUT / name
    if not p.exists():
        sys.exit(f"{p} is missing: run the script that writes it first (see README.md or run_all.py)")
    return pd.read_csv(p)
