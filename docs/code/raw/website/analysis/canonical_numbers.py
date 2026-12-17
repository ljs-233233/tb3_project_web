"""The website's canonical numbers: website/data/numbers.json and website/data/numbers.md.

Every number is read from a docs/data CSV (written by data.py from the analysis scripts) or from a
team file (cited as path:line; the line is found by searching the file, so the citation stays
right). The pages quote only these numbers (or the CSVs). Sections: the numbers by topic; a check of
the key claims of the site's story (confirmed or corrected); numbers in the team's documents that
must not be quoted; and definitions that differ between sources, with the rule the website uses.
Run time: a few seconds.
"""
import sys

sys.dont_write_bytecode = True
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
from datetime import date  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402
import fmt as F  # noqa: E402

C.NUMBERS.mkdir(parents=True, exist_ok=True)


def read(name):
    return pd.read_csv(C.DOCS_DATA / f"{name}.csv")


def cite(path, pattern, regex=False):
    """'path:line' of the first line of a repo file that contains pattern"""
    for i, ln in enumerate((C.ROOT / path).read_text().splitlines(), 1):
        if (re.search(pattern, ln) if regex else pattern in ln):
            return f"{path}:{i}"
    raise ValueError(f"{pattern!r} not found in {path}")


def git_show(spec):
    return subprocess.run(["git", "-C", str(C.ROOT), "show", spec], check=True, capture_output=True, text=True).stdout


RUNS, RSF, JT, JG, FACTS = read("runs"), read("real_slow_flat"), read("jitter"), read("jitter_groups"), read("facts")
RK, PI, AB, LP, LPI = read("sim_rank"), read("plant_id"), read("ablation"), read("lab8_vs_pp"), read("lab8_vs_pp_ideal")
LV, BEN, UV, LD, BP = read("lab8_vs_pp_variants"), read("sim_benchmark"), read("uneven_vs_flat"), read("nominal_ladder"), read("sim_to_real_by_path")
GV, ED, CC, REP = read("jitter_gazebo_vs_real"), read("error_decay"), read("compute_cost"), read("repeatability")
FK = FACTS.set_index("key")
rsf = RSF.set_index("controller_key")
jtf = JT[JT.floor == "flat"].set_index("controller_key")
real = RUNS[RUNS.env == "real"]
S = lambda ck: C.SHORT[ck]  # noqa: E731


class Numbers:
    def __init__(self):
        self.topics = []

    def topic(self, name, intro=""):
        self.topics.append(dict(topic=name, intro=intro, numbers=[]))

    def add(self, key, value, unit, display, definition, source, n=None):
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        if isinstance(value, float):
            value = round(value, 6)
        self.topics[-1]["numbers"].append(dict(key=key, value=value, unit=unit, display=display, definition=definition,
                                               n=n, source=source))

    def get(self, key):
        for t in self.topics:
            for x in t["numbers"]:
                if x["key"] == key:
                    return x
        raise KeyError(key)


N = Numbers()
DD = "docs/data/"


def med_str(g, col="rms_cm"):
    """'1.36 cm (n = 6, 0.81–1.92)'"""
    s = g[col]
    if len(s) == 1:
        return f"{F.cm(s.iloc[0])} cm (n = 1)"
    return f"{F.cm(s.median())} cm (n = {len(s)}, {F.rng(s.min(), s.max())})"


# ================================================================== setup (code facts)
N.topic("Setup", "What every controller is asked to do (the ROS 2 node's settings; the same in every simulator).")
TRK = "ros2_ws/src/tb3_tracking/tb3_tracking/track.py"
RLP = "ros2_ws/src/tb3_tracking/tb3_tracking/rl_policy.py"
N.add("tracked_point_m", 0.10, "m", "0.10 m", "the tracked point sits this far ahead of the wheel axle", cite(TRK, 'p("offset_l", 0.10)'))
N.add("control_rate_hz", 20, "Hz", "20 Hz (every 50 ms)", "control period of the node", cite(TRK, "CONTROL_PERIOD = 0.05"))
N.add("limits", [0.22, 2.0], "m/s, rad/s", "|v| ≤ 0.22 m/s, |ω| ≤ 2.0 rad/s", "command limits for every controller",
      cite(RLP, "V_MAX = 0.22") + "; " + cite(TRK, 'p("w_max", 2.0)'))
N.add("goal_rule", [0.05, 3.0], "m, s", "goal reached if the error is below 5 cm after the path ends; else 'settle time over' 3 s later",
      "end of a run", cite(TRK, 'p("settle_time", 3.0)') + "-122; " + cite(TRK, '"goal reached" if err < self.goal_tol'))
bands = []
for k in ("rl_lab8_v1", "rl_lab8_v2", "rl_lab8_op", "rl_lab8_smo", "rl_lab8_dec9", "rl_pp_v1", "rl_pp_op", "rl_pp_smo", "rl_pp_dec9"):
    dpol = np.load(C.POLICY[k])
    bands.append(f"{S(k)} ±{float(dpol['dv']):.3g} m/s / ±{float(dpol['dw']):.3g} rad/s")
N.add("residual_bands", "; ".join(bands), "", "; ".join(bands), "largest correction each residual policy may add to its base command "
      "(stored in each policy file; default 0.05 m/s / 0.5 rad/s)", "policy files from git (common.POLICY_SPECS); " + cite(RLP, "DV = 0.05"))

# ================================================================== headline
N.topic("Headline", "The robot, the runs and the best results.")
fv = lambda k: FK.loc[k, "value"]  # noqa: E731
N.add("real_runs", int(fv("real_runs")), "runs", "161", "logged real-robot runs (CSV + JSON logs in runs/ros, runs/real, "
      "runs/slower_real, runs/slow_uneven)", DD + "runs.csv, facts.csv (15_inventory.py)")
N.add("real_runs_flat", int(fv("real_runs_flat")), "runs", "121", "real runs filed as flat floor, including 3 whose floor is "
      "uncertain (118 certain)", DD + "facts.csv (15_inventory.py)")
N.add("real_runs_uneven", int(fv("real_runs_uneven")), "runs", "40", "real runs on the uneven floor (Dec 9)", DD + "facts.csv")
N.add("gazebo_runs", int(fv("gazebo_runs")), "runs", "20", "Gazebo runs (5 controllers x 4 paths, Nov 24); all reached the goal",
      DD + "facts.csv")
N.add("real_days", int(fv("real_days")), "days", "7", FK.loc["real_days", "definition"], DD + "facts.csv")
mins = float(fv("real_minutes"))
N.add("real_minutes", mins, "min", f"{mins:.0f} min", "sum of the logged durations of the 161 real runs (110.26 min)", DD + "facts.csv")
dist = float(fv("real_distance_m"))
N.add("real_distance_m", dist, "m", f"≈{dist:.0f} m", "robot-centre path length by odometry, summed over the real runs "
      "(computed for this site)", DD + "facts.csv (15_inventory.py)")
N.add("real_goals", int(fv("real_goal")), "runs", f"{int(fv('real_goal'))} of 161", "real runs that ended 'goal reached' "
      f"(flat {int(fv('real_goal_flat'))}/121, uneven {int(fv('real_goal_uneven'))}/40)", DD + "runs.csv, facts.csv")
N.add("real_controller_versions", int(fv("real_controller_versions")), "versions", "14", FK.loc["real_controller_versions", "definition"],
      DD + "facts.csv")
N.add("real_paths", int(fv("real_paths")), "paths", "10", FK.loc["real_paths", "definition"], DD + "facts.csv")
N.add("real_sessions", int(fv("real_sessions")), "sessions", "9", "Nov 19, 23, 24, Dec 6, 7, Dec 8 nominal, Dec 8 slow, Dec 9 flat, "
      "Dec 9 uneven", DD + "sessions.csv")
b = real.loc[real.rms_cm.idxmin()]
N.add("best_real_run_cm", float(b.rms_cm), "cm", f"{F.cm(b.rms_cm)} cm", f"lowest RMS of any real run: {b.label}, {b.path}, "
      f"{b.start_time} ({b.run_id}); this controller chatters", DD + "runs.csv")
for ck in ("rl_lab8_smo", "rl_pp_smo"):
    g = real[(real.controller_key == ck) & (real.speed == "slow") & (real.floor == "flat")]
    N.add(f"best_run_{ck}", float(g.rms_cm.min()), "cm", f"{F.cm(g.rms_cm.min())} cm", f"best slow-path flat-floor run of {S(ck)} "
          f"(smooth)", DD + "runs.csv")
bk = RSF[RSF.runs >= 3].set_index("controller_key").median_rms_cm.idxmin()
N.add("best_median_slow_flat", float(rsf.loc[bk, "median_rms_cm"]), "cm",
      med_str(real[(real.controller_key == bk) & (real.speed == "slow") & (real.floor == "flat")]),
      f"lowest median on the slow paths, flat floor (controllers with 3+ runs): {S(bk)}"
      + (" (chatters)" if rsf.loc[bk, "chatters"] else ""), DD + "real_slow_flat.csv")
for ck in ("rl_pp_smo", "rl_lab8_smo", "lab8"):
    g = real[(real.controller_key == ck) & (real.speed == "slow") & (real.floor == "flat")]
    N.add(f"median_slow_flat_{ck}", float(g.rms_cm.median()), "cm", med_str(g), f"{S(ck)}: median RMS on the slow paths, flat floor "
          f"(jitter {F.jit(rsf.loc[ck, 'median_jitter_rad_s_per_step'])} rad/s per step)", DD + "real_slow_flat.csv")
rr = float(fv("repeat_median_ratio"))
N.add("repeat_spread", rr, "x", F.ratio(rr), f"median worst/best RMS over the {int(fv('repeat_configurations'))} configurations "
      "(controller version x path x floor) run 2 or more times; floor-uncertain runs left out "
      f"({int(fv('repeat_2x_or_more'))} of them differ by 2x or more)", DD + "repeatability.csv, facts.csv (15_inventory.py)",
      n=int(fv("repeat_configurations")))
N.add("configurations", int(fv("configurations")), "configurations", f"{int(fv('configurations'))} ({int(fv('configurations_single_run'))} run once)",
      "real-robot configurations (controller version x path x floor)", DD + "repeatability.csv")
N.add("slow_flat_configurations_3plus", int(fv("slow_flat_configurations_3plus")), "configurations",
      f"{int(fv('slow_flat_configurations_3plus'))} of {int(fv('slow_flat_configurations'))}",
      "slow-path flat-floor configurations that reached the 3 repeats LAB_GUIDE.md asked for (1 if the floor-uncertain runs "
      "are counted as flat)", DD + "facts.csv; " + cite("LAB_GUIDE.md", "run each controller **3 times**"))
N.add("failed_runs", int(fv("real_no_goal")), "runs", "28", f"real runs that missed the goal; {int(fv('failed_pp_family'))} of them "
      "used pure pursuit or RL + pure pursuit", DD + "runs.csv, facts.csv")

# ================================================================== results table
N.topic("Results table (real robot, slow paths, flat floor)",
        "One row per controller version (docs/data/real_slow_flat.csv). Median RMS by wheel odometry; predictions are the same "
        "controller simulated on each run's path; ratios are medians of run-by-run ratios.")
for ck, r in rsf.iterrows():
    g = real[(real.controller_key == ck) & (real.speed == "slow") & (real.floor == "flat")]
    N.add(f"slow_flat.{ck}", float(r.median_rms_cm), "cm",
          f"{med_str(g)}; {r.goals}/{r.runs} goals; jitter {F.jit(r.median_jitter_rad_s_per_step)}"
          f"{' (chatters)' if r.chatters else ''}; MuJoCo {F.cm3(r.mujoco_pred_cm)} cm, real ÷ MuJoCo {F.ratio(r.real_over_mujoco)}; "
          f"identified model {F.cm(r.identified_pred_cm)} cm, real ÷ identified {F.ratio(r.real_over_identified)}",
          f"{C.LONG[ck]}: paths {r.paths}", DD + "real_slow_flat.csv (data.py from 01, 02, 07)", n=int(r.runs))
lab_all = real[(real.controller_key == "lab8") & (real.speed == "slow") & real.floor.isin(["flat", "flat-uncertain"])]
N.add("slow_flat.lab8_incl_uncertain", float(lab_all.rms_cm.median()), "cm", med_str(lab_all),
      "Lab 8 on the slow paths if the 3 floor-uncertain sine runs are counted as flat (NOT the website's rule)", DD + "runs.csv", n=len(lab_all))

# ================================================================== sim-to-real
N.topic("Sim-to-real gap", "How much worse the robot was than the simulators, and why.")
ro = RSF.set_index("controller_key").real_over_mujoco
N.add("real_over_mujoco_min", float(ro.min()), "x", f"{F.ratio(ro.min())} ({S(ro.idxmin())})", "smallest real ÷ MuJoCo ratio "
      "(slow paths, flat floor; median of run-by-run ratios)", DD + "real_slow_flat.csv")
N.add("real_over_mujoco_max", float(ro.max()), "x", f"{F.ratio(ro.max())} ({S(ro.idxmax())})", "largest real ÷ MuJoCo ratio",
      DD + "real_slow_flat.csv")
for ck in ("pp", "rl_pp_smo", "rl_lab8_smo", "lab8", "rl_pp_dec9", "lab8_tuned", "rl_lab8_op", "pp_tuned", "rl_pp_op", "rl_lab8_dec9"):
    r = rsf.loc[ck]
    N.add(f"real_over_mujoco.{ck}", float(r.real_over_mujoco), "x", F.ratio(r.real_over_mujoco),
          f"{S(ck)}: real ÷ MuJoCo, slow flat (real-like {F.ratio(r.real_over_reallike)}, identified {F.ratio(r.real_over_identified)})",
          DD + "real_slow_flat.csv", n=int(r.runs))
smooth = RSF[~RSF.chatters]
chat = RSF[RSF.chatters & (RSF.runs >= 3)]
N.add("real_over_reallike_smooth", [float(smooth.real_over_reallike.min()), float(smooth.real_over_reallike.max())], "x",
      f"{F.ratio(smooth.real_over_reallike.min())}–{F.ratio(smooth.real_over_reallike.max())}",
      "range of real ÷ real-like over the smooth controllers (Lab 8, PP, RL+Lab 8 v4, RL+PP v4)", DD + "real_slow_flat.csv")
N.add("real_over_reallike_chattering", [float(chat.real_over_reallike.min()), float(chat.real_over_reallike.max())], "x",
      f"{F.ratio(chat.real_over_reallike.min())}–{F.ratio(chat.real_over_reallike.max())}",
      "range of real ÷ real-like over the chattering controllers with 3+ runs", DD + "real_slow_flat.csv")
idn = RSF[RSF.runs >= 3].real_over_identified
N.add("identified_within", int(((idn >= 0.8) & (idn <= 1.4)).sum()), "controllers",
      f"{int(((idn >= 0.8) & (idn <= 1.4)).sum())} of {len(idn)}", "controllers (3+ runs) whose real median is within 0.8–1.4x of "
      "the identified model's prediction (run-by-run ratio)", DD + "real_slow_flat.csv")
rk = RK.set_index("sim")
for s in ("mujoco", "reallike", "gzlate", "identified", "reallike_d2"):
    r = rk.loc[s]
    N.add(f"spearman_error.{s}", float(r.error_spearman), "", f"ρ = {F.num(r.error_spearman)} (p = {F.num(r.error_p_value)})",
          f"rank agreement of the {r.sim_label}'s predictions (mean over the 4 slow paths) with the real medians of the "
          f"{int(r.controllers)} controllers with 3+ slow flat runs (path-matched: {F.num(r.error_spearman_path_matched)})",
          DD + "sim_rank.csv (08_sim2real.py)", n=int(r.controllers))
pid = PI.set_index("source")
for s, lab_ in (("real_unsaturated", "real robot, unsaturated runs"), ("real_flat", "real robot, flat floor, all fitted runs"),
                ("real_uneven", "real robot, uneven floor"), ("sim_mujoco", "MuJoCo"), ("gazebo", "Gazebo"),
                ("sim_reallike", "the team's real-like model")):
    r = pid.loc[s]
    N.add(f"response_delay_ms.{s}", float(r.turn_delay_plus_lag_ms), "ms",
          f"{F.ms(r.turn_delay_plus_lag_ms)} ms (IQR {F.ms(r.turn_delay_plus_lag_q1_ms)}–{F.ms(r.turn_delay_plus_lag_q3_ms)})",
          f"{lab_}: fitted delay + lag from the turn command to the odometry heading (pure delay {F.ms(r.turn_delay_ms)} ms, lag "
          f"{F.ms(r.turn_lag_ms)} ms; turn gain {F.num(r.turn_gain)})", DD + "plant_id.csv (03_plant_id.py)", n=int(r.turn_fits))
r = pid.loc["real_all"]
N.add("response_delay_ms.real_all", float(r.turn_delay_plus_lag_ms), "ms", f"{F.ms(r.turn_delay_plus_lag_ms)} ms",
      "all fitted real runs, flat and uneven floor together", DD + "plant_id.csv (03_plant_id.py)", n=int(r.turn_fits))
r = pid.loc["real_unsaturated"]
N.add("turn_gain_unsaturated", float(r.turn_gain), "", F.num(r.turn_gain), "achieved / commanded turn rate on unsaturated real runs",
      DD + "plant_id.csv", n=int(r.turn_fits))
N.add("speed_gain_unsaturated", float(r.speed_gain), "", F.num(r.speed_gain), "achieved / commanded speed on unsaturated real runs "
      f"(only {int(r.speed_fits)} speed fits; all flat runs: {F.num(pid.loc['real_flat', 'speed_gain'])}, saturation lowers it)",
      DD + "plant_id.csv", n=int(r.speed_fits))
N.add("identified_model", "150 ms delay, 50 ms first-order wheel lag, wheel speed x 0.94, 0.19 m/s cap", "", "150 ms / 50 ms / 0.94 / 0.19 m/s",
      "the model fitted to the robot logs for this site (07_identified_model.py; delay and gains from 03_plant_id.py, cap from "
      "sim/tune_classical.py:64)", "website/analysis/07_identified_model.py")
ab = AB.set_index(["controller_key", "variant"])
N.add("ablation.lab8_speed_shortfall", [float(ab.loc[("lab8", "identified"), "along_mean_cm"]), float(ab.loc[("lab8", "no_gain_loss"), "along_mean_cm"])],
      "cm", f"along-track mean {F.cm(ab.loc[('lab8', 'identified'), 'along_mean_cm'])} → {F.cm(ab.loc[('lab8', 'no_gain_loss'), 'along_mean_cm'])} cm; "
      f"RMS {F.cm(ab.loc[('lab8', 'identified'), 'rms_cm'])} → {F.cm(ab.loc[('lab8', 'no_gain_loss'), 'rms_cm'])} cm",
      "Lab 8 in the identified model, mean over the 4 slow paths, with and without the 6 % speed shortfall", DD + "ablation.csv (09_ablation.py)")
q = LP[(LP.source == "real_flat") & (LP.controller_key == "lab8") & LP.path.str.endswith("_slow")]
N.add("lab8_real_along_mean", [float(q.along_mean_cm.min()), float(q.along_mean_cm.max())], "cm",
      f"{F.cm(q.along_mean_cm.min())} to {F.cm(q.along_mean_cm.max())} cm",
      "Lab 8's mean along-track error on the real slow paths, flat floor (median per path over its runs; negative = behind "
      "schedule), next to the identified model's value above", DD + "lab8_vs_pp.csv (04_pp_vs_lab8.py)", n=int(q.runs.sum()))
for ck in ("lab8_tuned", "rl_lab8_op", "rl_lab8_dec9", "pp_tuned", "rl_pp_dec9", "rl_pp_op"):
    N.add(f"ablation.no_delay_jitter.{ck}", [float(ab.loc[(ck, "identified"), "jitter_rad_s_per_step"]), float(ab.loc[(ck, "no_delay"), "jitter_rad_s_per_step"])],
          "rad/s per step", f"{F.jit(ab.loc[(ck, 'identified'), 'jitter_rad_s_per_step'])} → {F.jit(ab.loc[(ck, 'no_delay'), 'jitter_rad_s_per_step'])}",
          f"{S(ck)}: turn jitter in the identified model, then with only its delay removed", DD + "ablation.csv")
dm = pd.read_csv(C.ROOT / "presentation/data/explain_demands.csv")
nomd = dm[dm.version == "normal"]
N.add("paths_need_over_0p19", [float(nomd.pct_over_0p19.min()), float(nomd.pct_over_0p19.max())], "%",
      f"{F.pct(nomd.pct_over_0p19.min())}–{F.pct(nomd.pct_over_0p19.max())} % of the time",
      "share of the time the full-speed paths (eight, sine, spiral, star, rounded star) need a wheel faster than 0.19 m/s for "
      "perfect tracking (full-size star: 80 %)", "presentation/data/explain_demands.csv; presentation/notes/explain.md:47-52")
N.add("paths_peak_wheel_need", float(dm.fastest_wheel_mps.max()), "m/s", f"{dm.fastest_wheel_mps.max():.3f} m/s",
      "fastest wheel speed a full-speed path needs (star and rounded star); the slow copies need at most 0.17 m/s",
      "presentation/data/explain_demands.csv; " + cite("LAB_GUIDE.md", "needs up to 0.25 m/s"))
N.add("real_wheel_top_speed", 0.19, "m/s", "≈0.19 m/s", "the real robot's top wheel speed as measured by the team from odometry",
      cite("sim/tune_classical.py", "REAL_WHEEL = 0.19") + "; " + cite("LAB_GUIDE.md", "top out near"))
N.add("mujoco_wheel_cap", 0.2277, "m/s", "0.228 m/s", "MuJoCo's wheel speed limit (6.9 rad/s x 0.033 m)", cite("sim/tb3sim/trajectories.py", "WHEEL_RIM_MAX = 6.9") + "; " + cite("sim/tb3sim/burger.xml", 'ctrlrange="-6.9 6.9"'))
lad = LD.set_index(["controller_key", "path"])
for ck, p in (("lab8", "eight"), ("rl_pure", "eight")):
    r = lad.loc[(ck, p)]
    N.add(f"ladder.{ck}.{p}", [float(r.mujoco_cm), float(r.gazebo_cm), float(r.real_median_cm)], "cm",
          f"MuJoCo {F.cm(r.mujoco_cm)} → Gazebo {F.cm(r.gazebo_cm)} → robot {F.cm(r.real_median_cm)} cm (n = {int(r.real_n)})",
          f"{S(ck)} on the figure-eight", DD + "nominal_ladder.csv", n=int(r.real_n))
gm = BEN[(BEN.generation == "A") & (BEN.path_set == "4 shared paths (full star)")]
for ck in ("lab8", "pp", "rl_pure", "rl_lab8_v1", "rl_pp_v1"):
    a_ = float(gm[(gm.sim == "MuJoCo") & (gm.controller_key == ck)].mean_rms_cm.iloc[0])
    g_ = float(gm[(gm.sim == "Gazebo (logged runs)") & (gm.controller_key == ck)].mean_rms_cm.iloc[0])
    N.add(f"gazebo_over_mujoco.{ck}", g_ / a_, "x", f"{F.cm(a_)} → {F.cm(g_)} cm ({F.ratio(g_ / a_)})",
          f"{S(ck)}: mean over the 4 shared paths, MuJoCo vs the logged Gazebo runs", DD + "sim_benchmark.csv")
gz_share = float(FK.loc["Gazebo logs: share of time stamps with exactly 2 rows, lowest over the 20 runs", "value"])
N.add("gazebo_rows_per_tick", 2, "rows per 0.1 s", "2 rows per 0.1 s (effectively 10 Hz control)",
      f"in every Gazebo log at least {gz_share * 100:.0f} % of the simulated-time stamps (0.1 s apart) have exactly 2 rows: the 20 Hz "
      "node ran twice per clock jump on the same pose", DD + "facts.csv (13_odom_timing_stats.py)")

# ================================================================== jitter
N.topic("Jitter", "Turn-command jitter = mean |change of the turn-rate command| between consecutive 50 ms commands (rad/s per step); "
                  "real robot, slow paths, flat floor unless stated.")
for ck in ("lab8", "rl_lab8_smo", "pp", "rl_pp_smo", "lab8_tuned", "pp_tuned", "rl_lab8_dec9", "rl_lab8_op", "rl_pp_dec9", "rl_pp_op",
           "rl_lab8_v1", "rl_pp_v1"):
    r = jtf.loc[ck]
    rng_ = f" ({F.jit(r.jitter_min)}–{F.jit(r.jitter_max)})" if r.runs > 1 else ""
    N.add(f"jitter.{ck}", float(r.jitter_median), "rad/s per step", F.jit(r.jitter_median) + rng_,
          f"{S(ck)}: median over {int(r.runs)} runs; turn reversals {F.num(r.turn_reversals_per_s)}/s, heading wobble "
          f"{F.num(r.heading_wobble_deg, 1)}°, peak {F.num(r.peak_hz)} Hz", DD + "jitter.csv (01, 05, 06, 08)", n=int(r.runs))
ch = jtf[jtf.chatters & (jtf.runs >= 3)]
sm = jtf[~jtf.chatters]
N.add("jitter_chattering_range", [float(ch.jitter_median.min()), float(ch.jitter_median.max())], "rad/s per step",
      f"{F.jit(ch.jitter_median.min())}–{F.jit(ch.jitter_median.max())}", "medians of the chattering controllers with 3+ runs (tuned "
      "Lab 8 and PP, RL+Lab 8 Dec 9 and v3, RL+PP Dec 9 and v3); the single v1 runs: 0.114 and 0.121", DD + "jitter.csv")
pk = ch[ch.peak_hz > 0.5].peak_hz
lc = ch[ch.peak_hz > 0.5]
N.add("jitter_reversals_chattering", [float(lc.turn_reversals_per_s.min()), float(lc.turn_reversals_per_s.max())], "1/s",
      f"{F.num(lc.turn_reversals_per_s.min(), 1)}–{F.num(lc.turn_reversals_per_s.max(), 1)} per s",
      "turn-command sign reversals per second of the chattering controllers whose turn command has a clear ~1 Hz spectral peak "
      f"({', '.join(S(k) for k in lc.index)}; median of runs). PP tuned also wobbles but reverses only "
      f"{F.num(jtf.loc['pp_tuned', 'turn_reversals_per_s'])}/s with no clear peak; the slow paths themselves need at most 0.22/s",
      DD + "jitter.csv")
N.add("jitter_peak_hz", [float(pk.min()), float(pk.max())], "Hz", f"{F.num(pk.min())}–{F.num(pk.max())} Hz ({len(pk)} of {len(ch)})",
      "frequency of the turn command's spectral peak for the chattering controllers with a clear peak", DD + "jitter.csv")
N.add("heading_wobble", [float(ch.heading_wobble_deg.min()), float(ch.heading_wobble_deg.max()), float(sm[sm.index.isin(['lab8', 'rl_lab8_smo'])].heading_wobble_deg.min()),
      float(sm[sm.index.isin(['lab8', 'rl_lab8_smo'])].heading_wobble_deg.max())], "deg",
      f"{F.num(ch.heading_wobble_deg.min(), 1)}–{F.num(ch.heading_wobble_deg.max(), 1)}° vs "
      f"{F.num(sm[sm.index.isin(['lab8', 'rl_lab8_smo'])].heading_wobble_deg.min(), 2)}–{F.num(sm[sm.index.isin(['lab8', 'rl_lab8_smo'])].heading_wobble_deg.max(), 2)}°",
      "heading wobble: chattering controllers vs Lab 8 and RL+Lab 8 v4", DD + "jitter.csv")
edge = jtf[jtf.index.isin(["rl_lab8_v1", "rl_lab8_dec9", "rl_lab8_op", "rl_pp_v1", "rl_pp_dec9", "rl_pp_op"])].residual_at_edge_pct
N.add("residual_at_edge", [float(edge.min()), float(edge.max())], "%", f"{F.pct(edge.min())}–{F.pct(edge.max())} % of ticks",
      "fresh-pose residual policies (v1, Dec 9, v3): share of ticks whose turn correction sits at a band edge (v4: "
      f"{F.pct(jtf.loc['rl_lab8_smo', 'residual_at_edge_pct'])} % and {F.pct(jtf.loc['rl_pp_smo', 'residual_at_edge_pct'])} %)", DD + "jitter.csv (06_residual_usage.py)")
N.add("lateral_gain", [float(jtf.loc["lab8", "lateral_gain_median"]), float(jtf.loc["lab8_tuned", "lateral_gain_median"])], "rad/s per cm",
      f"{F.num(jtf.loc['lab8', 'lateral_gain_median'])} vs {F.num(jtf.loc['lab8_tuned', 'lateral_gain_median'])}",
      "change of the turn command per cm of sideways robot displacement: Lab 8 vs tuned Lab 8", DD + "jitter.csv (05_sensitivity.py)")
tuned = json.loads((C.ROOT / "results/tuned_classical.json").read_text())
ks = tuned["lab8"]["k_side"]
N.add("delay_margin_s", [float(np.pi / 2 / 1.0), float(np.pi / 2 / ks)], "s", f"≈{np.pi / 2:.1f} s (k = 1) vs ≈{np.pi / 2 / ks:.2f} s (k = {ks:.2f})",
      "largest loop delay D before the delayed error loop de/dt = -k e(t - D) oscillates: kD < π/2 (a textbook result, used as "
      "a rule of thumb; Lab 8 k = 1 /s, tuned Lab 8 sideways gain k_side)", "results/tuned_classical.json; standard delay-equation result")
for s in ("identified", "mujoco", "reallike", "delay50", "gzlate"):
    r = rk.loc[s]
    N.add(f"jitter_prediction.{s}", float(r.jitter_log_corr), "", f"log-correlation {F.num(r.jitter_log_corr)} (Spearman {F.num(r.jitter_spearman)})",
          f"how well the {r.sim_label}'s jitter predicts the real jitter over 10 controllers", DD + "sim_rank.csv (08_sim2real.py)", n=10)
bn = BEN[(BEN.generation == "B") & (BEN.path_set == "50 held-out paths") & (BEN.sim == "delay 50 ms")].set_index("controller_key")
for ck in ("lab8_tuned", "rl_lab8_op", "rl_lab8_dec9", "rl_pp_op"):
    N.add(f"jitter_delay50_sim.{ck}", float(bn.loc[ck, "mean_jitter_rad_s_per_step"]), "rad/s per step", F.jit(bn.loc[ck, "mean_jitter_rad_s_per_step"]),
          f"{S(ck)}'s jitter in the 50 ms delay model on the 50 held-out paths, the model the team tuned and selected on "
          f"({'it chattered there too' if ck == 'rl_pp_op' else 'no chatter there'}); on the robot {F.jit(jtf.loc[ck, 'jitter_median'])}",
          DD + "sim_benchmark.csv; results/classical_vs_rl.md:11-20")
v4 = real[real.controller_key.isin(["rl_lab8_smo", "rl_pp_smo"]) & (real.speed == "slow") & real.floor.isin(["flat", "uneven"])]
N.add("v4_slow_goals", int(v4.reached_goal.sum()), "runs", f"{int(v4.reached_goal.sum())} of {len(v4)}",
      "slow-path runs of the two v4 policies (flat and uneven floor) that reached the goal", DD + "runs.csv", n=len(v4))
v3 = real[(real.controller_key == "rl_lab8_op") & (real.speed == "slow") & real.floor.isin(["flat", "uneven"])]
v3pp = real[(real.controller_key == "rl_pp_op") & (real.speed == "slow") & real.floor.isin(["flat", "uneven"])]
N.add("v3_slow_goals", int(v3.reached_goal.sum() + v3pp.reached_goal.sum()), "runs",
      f"{int(v3.reached_goal.sum() + v3pp.reached_goal.sum())} of {len(v3) + len(v3pp)}", "slow-path runs of the two v3 policies that "
      "reached the goal", DD + "runs.csv", n=len(v3) + len(v3pp))
jg = JG[JG.run_set != "all slow runs"].set_index("group")
for gname in ("smooth", "chattering"):
    r = jg.loc[gname]
    N.add(f"jitter_group.{gname}", float(r.rms_median_cm), "cm",
          f"median {F.cm(r.rms_median_cm)} cm, {F.pct(r.runs_over_5cm_pct)} % of runs above 5 cm, {F.pct(r.no_goal_pct)} % missed the goal "
          f"(n = {int(r.runs)})", f"{gname} controllers, all real slow-path runs (flat + uneven; floor-uncertain left out): "
          f"{r.controllers}", DD + "jitter_groups.csv (10_jitter_effects.py)", n=int(r.runs))
for k in ("spearman jit_mean vs heading_wobble_deg (all)", "spearman jit_mean vs wheel019 (all)", "spearman wheel019 vs rms_cm (all)",
          "spearman jit_mean vs rms_cm (all)", "spearman stale_pct vs jit_mean (all)"):
    N.add("corr." + k.split(" ", 1)[1].replace(" (all)", "").replace(" ", "_"), float(FK.loc[k, "value"]), "",
          f"ρ = {F.num(float(FK.loc[k, 'value']))}", FK.loc[k, "definition"], DD + "facts.csv (10_jitter_effects.py)")
gv = GV.set_index("controller_key")
N.add("gazebo_jitter_lab8", [float(gv.loc["lab8", "gazebo_jitter_per_0p1s"]), float(gv.loc["lab8", "real_jitter_per_0p1s"])], "rad/s",
      f"{F.jit(gv.loc['lab8', 'gazebo_jitter_per_0p1s'])} (Gazebo) vs {F.jit(gv.loc['lab8', 'real_jitter_per_0p1s'])} (robot), per 0.1 s",
      "Lab 8's jitter on the common 0.1 s step; the team's Gazebo jitter (per logged row) is "
      f"{F.jit(gv.loc['lab8', 'gazebo_jitter_per_row'])}", DD + "jitter_gazebo_vs_real.csv")
for k, lab_ in (("stale-pose ticks, median % of moving ticks", "odom_stall_median_pct"), ("runs with a stale streak >= 0.25 s (5 ticks)", "odom_freeze_runs"),
                ("runs with >= 1 isolated backward pose jump > 3 mm", "odom_backjump_runs"),
                ("command jump after an odometry stall / other ticks, median ratio (all real runs)", "stall_command_jump_ratio")):
    v = FK.loc[k, "value"]
    N.add(lab_, v, "", str(v), k + (f" ({FK.loc[k, 'definition']})" if isinstance(FK.loc[k, 'definition'], str) and FK.loc[k, 'definition'] else ""),
          DD + "facts.csv (13_odom_timing_stats.py)")

# ================================================================== Lab 8 vs pure pursuit
N.topic("Lab 8 vs pure pursuit", "Pure pursuit = the team's adapted version (carrot 0.4 s ahead on the centre path, speed loop k_v = 4 /s, "
                                 "5 cm lookahead floor, can reverse).")
lp = LP.set_index(["source", "path", "controller_key"])
for src_, p in (("sim_mujoco", "star"), ("sim_ideal", "star"), ("gazebo", "star_full"), ("sim_mujoco", "star_round"), ("sim_mujoco", "sine"),
                ("sim_mujoco", "eight")):
    a_, b_ = lp.loc[(src_, p, "lab8"), "rms_cm"], lp.loc[(src_, p, "pp"), "rms_cm"]
    N.add(f"lab8_vs_pp.{src_}.{p}", [float(a_), float(b_)], "cm", f"{F.cm(a_)} vs {F.cm(b_)} cm",
          f"Lab 8 vs pure pursuit, {lp.loc[(src_, p, 'lab8'), 'source_label']}, {p}", DD + "lab8_vs_pp.csv (04_pp_vs_lab8.py)")
r = lp.loc[("sim_mujoco", "star", "pp")]
N.add("pp_star_along_share", float(r.along_share_pct), "%", f"{F.pct(r.along_share_pct)} %", "share of pure pursuit's squared error "
      f"that is along the path, MuJoCo half star (mean {F.cm(r.along_mean_cm)} cm behind, {F.num(r.time_lag_s)} s late)", DD + "lab8_vs_pp.csv")
N.add("pp_star_tip_peak", [float(lp.loc[("sim_mujoco", "star", "lab8"), "tip_peak_err_cm"]), float(r.tip_peak_err_cm)], "cm",
      f"{F.cm(lp.loc[('sim_mujoco', 'star', 'lab8'), 'tip_peak_err_cm'])} vs {F.cm(r.tip_peak_err_cm)} cm",
      f"median peak error around the half star's tips, MuJoCo, Lab 8 vs pure pursuit (pure pursuit's peak on the outside of the "
      f"turn at {F.pct(100 - r.tip_peak_inside_pct)} % of tips)", DD + "lab8_vs_pp.csv")
pi_ = LPI.set_index(["path", "controller_key"])
N.add("centre_reverses_star", float(pi_.loc[("star", "pp"), "centre_backs_up_pct"]), "%", f"{F.pct(pi_.loc[('star', 'pp'), 'centre_backs_up_pct'])} % of the time",
      "share of the half star during which the robot's centre must drive backwards to keep the tracked point on the reference",
      DD + "lab8_vs_pp_ideal.csv (16_pp_mechanism.py); presentation/notes/explain.md:50")
N.add("pp_falls_behind_star", float(pi_.loc[("star", "pp"), "behind_max_cm"]), "cm", f"≈{pi_.loc[('star', 'pp'), 'behind_max_cm']:.0f} cm",
      "largest distance pure pursuit's centre falls behind its centre reference on the half star (ideal unicycle)", DD + "lab8_vs_pp_ideal.csv")
hr = 0.22 - float(pi_.loc[("star", "pp"), "ref_speed_max"])
N.add("pp_speed_headroom_star", hr, "m/s", f"{hr:.3f} m/s", "speed left above the half star's reference speed "
      f"({pi_.loc[('star', 'pp'), 'ref_speed_max']:.3f} m/s) before the 0.22 m/s command limit", DD + "lab8_vs_pp_ideal.csv")
lv = LV[LV.study == "lookahead floor"].set_index(["path", "variant"])
N.add("lookahead_floor_sine", [float(lv.loc[("sine", "PP, lookahead floor 5 cm (as built)"), "rms_cm"]),
                               float(lv.loc[("sine", "PP, lookahead floor 2.05 cm"), "rms_cm"]), float(lv.loc[("sine", "Lab 8 (as built)"), "rms_cm"])],
      "cm", f"{F.cm3(lv.loc[('sine', 'PP, lookahead floor 5 cm (as built)'), 'rms_cm'])} → {F.cm3(lv.loc[('sine', 'PP, lookahead floor 2.05 cm'), 'rms_cm'])} cm "
            f"(Lab 8 {F.cm3(lv.loc[('sine', 'Lab 8 (as built)'), 'rms_cm'])} cm)",
      "pure pursuit on the sine with its 5 cm lookahead floor lowered to 2.05 cm (ideal unicycle); on the half star the lower floor "
      f"does not help ({F.cm(lv.loc[('star', 'PP, lookahead floor 5 cm (as built)'), 'rms_cm'])} → {F.cm(lv.loc[('star', 'PP, lookahead floor 2.05 cm'), 'rms_cm'])} cm)",
      DD + "lab8_vs_pp_variants.csv (16_pp_mechanism.py)")
N.add("pp_wheel_demand", [float(jtf.loc["lab8", "wheel_ge_0p19_pct"]), float(jtf.loc["pp", "wheel_ge_0p19_pct"])], "%",
      f"{F.pct(jtf.loc['pp', 'wheel_ge_0p19_pct'])} % vs {F.pct(jtf.loc['lab8', 'wheel_ge_0p19_pct'])} % of ticks",
      "pure pursuit vs Lab 8: median share of ticks asking a wheel for >= 0.19 m/s (real, slow flat)", DD + "jitter.csv")
for ck in ("pp", "lab8"):
    g = real[real.controller_key == ck]
    N.add(f"missed_goal.{ck}", int((~g.reached_goal).sum()), "runs", f"{int((~g.reached_goal).sum())} of {len(g)}",
          f"real runs of {S(ck)} (all paths and floors) that missed the goal", DD + "runs.csv", n=len(g))
mj = BEN[(BEN.generation == "B") & (BEN.path_set == "4 slow paths") & (BEN.sim == "MuJoCo")].set_index("controller_key").mean_rms_cm
ga_pp = float(gm[(gm.sim == "MuJoCo") & (gm.controller_key == "pp")].mean_rms_cm.iloc[0])
ga_l8 = float(gm[(gm.sim == "MuJoCo") & (gm.controller_key == "lab8")].mean_rms_cm.iloc[0])
real_ratio = float(rsf.loc["pp", "median_rms_cm"] / rsf.loc["lab8", "median_rms_cm"])
N.add("pp_over_lab8_mujoco", [ga_pp / ga_l8, float(mj["pp"] / mj["lab8"])], "x", f"{F.ratio(ga_pp / ga_l8)} (4 shared paths, Nov 24) / "
      f"{F.ratio(mj['pp'] / mj['lab8'])} (4 slow paths)", "pure pursuit's mean error ÷ Lab 8's in MuJoCo", DD + "sim_benchmark.csv")
N.add("pp_over_lab8_real", real_ratio, "x", F.ratio(real_ratio), "pure pursuit's median ÷ Lab 8's median on the robot (slow paths, flat "
      f"floor: {F.cm(rsf.loc['pp', 'median_rms_cm'])} / {F.cm(rsf.loc['lab8', 'median_rms_cm'])} cm)", DD + "real_slow_flat.csv")
same_ratio = float(rsf.loc["pp", "mujoco_pred_cm"] / rsf.loc["lab8", "mujoco_pred_cm"])
N.add("pp_over_lab8_mujoco_same_runs", same_ratio, "x", f"{F.ratio(same_ratio)} ({F.cm(rsf.loc['pp', 'mujoco_pred_cm'])} / "
      f"{F.cm(rsf.loc['lab8', 'mujoco_pred_cm'])} cm)", "pure pursuit's ÷ Lab 8's MuJoCo prediction for the same runs as "
      "pp_over_lab8_real (median over each controller's slow flat-floor runs of the simulated RMS on that run's path): the "
      "like-for-like MuJoCo counterpart of the real 1.8×", DD + "real_slow_flat.csv")
gd = gm.set_index(["sim", "controller_key"]).mean_rms_cm
N.add("delay_tolerance", {k: [float(gd[(s, k)]) for s in ("ideal", "delay 50 ms", "delay 100 ms", "delay 150 ms")] for k in ("pp", "lab8", "lab8_k8")},
      "cm", f"PP {F.cm(gd[('ideal', 'pp')])} → {F.cm(gd[('delay 150 ms', 'pp')])} cm, Lab 8 {F.cm(gd[('ideal', 'lab8')])} → "
            f"{F.cm(gd[('delay 150 ms', 'lab8')])} cm, Lab 8 k = 8 {F.cm(gd[('ideal', 'lab8_k8')])} → {F.cm(gd[('delay 150 ms', 'lab8_k8')])} cm",
      "mean error over the 4 shared paths, ideal model → 150 ms command delay", DD + "sim_benchmark.csv; results/controllers_compare.md:21-29")
ed = ED.set_index(["case", "controller_key"])
N.add("error_decay_lab8", float(ed.loc[("point 5 cm to the side", "lab8"), "ratio_at_1s"]), "", f"{F.num(ed.loc[('point 5 cm to the side', 'lab8'), 'ratio_at_1s'], 3)} after 1 s",
      "Lab 8: remaining fraction of a 5 cm sideways error after 1 s (theory e^-1 = 0.368; discrete 0.95^20 = 0.358)", DD + "error_decay.csv")

# ================================================================== terrain
N.topic("Uneven floor and terrain", "The 40 Dec 9 runs used the flat-floor controllers unchanged; the terrain work (tip guard, IMU "
                                     "controllers, v5) is simulation only.")
uf = FK
n_up = int((UV.uneven_median_cm > UV.flat_median_cm).sum())
N.add("uneven_cells_worse", n_up, "cells", f"{n_up} of {len(UV)}", "controller x path cells where the uneven-floor median is higher "
      f"(sign test p = {float(uf.loc['sign test p, two-sided', 'value']):.2f} two-sided)", DD + "uneven_vs_flat.csv (18_terrain.py)")
N.add("uneven_median_ratio", float(uf.loc["median of uneven / flat median ratios", "value"]), "x",
      F.ratio(float(uf.loc["median of uneven / flat median ratios", "value"])), "median of the 30 uneven/flat ratios", DD + "facts.csv")
N.add("uneven_runs_median", float(uf.loc["median RMS of all uneven-floor runs, cm", "value"]), "cm",
      f"{F.cm(float(uf.loc['median RMS of all uneven-floor runs, cm', 'value']))} cm (n = 40) vs {F.cm(float(uf.loc['median RMS of those flat-floor runs, cm', 'value']))} cm (n = 41) flat",
      "median RMS of all uneven-floor runs vs the flat-floor runs of the same controllers and paths", DD + "facts.csv")
N.add("uneven_goals", int(float(uf.loc["uneven-floor runs that reached the goal", "value"])), "runs", "36 of 40", "uneven-floor runs that "
      "reached the goal", DD + "facts.csv")
for fl in ("flat", "uneven"):
    N.add(f"imu_pitch_change.{fl}", float(uf.loc[f"imu {fl} pitch_change_median_deg", "value"]), "deg",
          f"{F.num(float(uf.loc[f'imu {fl} pitch_change_median_deg', 'value']), 1)}° (n = {int(float(uf.loc[f'imu {fl} runs', 'value']))})",
          f"median over {fl}-floor runs of the largest pitch change (roll: {F.num(float(uf.loc[f'imu {fl} roll_change_median_deg', 'value']), 1)}°; "
          f"lowest tip margin {F.num(float(uf.loc[f'imu {fl} tip_margin_lowest_mm', 'value']), 1)} mm)", DD + "imu.csv, facts.csv (18_terrain.py)")
tip = pd.read_csv(C.ROOT / "presentation/data/terrain_tip_sim.csv")
ab_ = tip[(tip["mode"] == "abrupt") & tip.tipped]
flip = float(ab_[ab_.v0 == ab_.v0.max()].slope_deg.min())
gd_tip = tip[tip["mode"] == "guard"]
N.add("tip_abrupt_flip_deg", flip, "deg", f"{flip:g}°", f"MuJoCo: an abrupt stop from {ab_.v0.max():g} m/s tips the robot on a downhill of "
      f"{flip:g}° or more (from 0.15 m/s: {ab_[ab_.v0 == 0.15].slope_deg.min():g}°, 0.10 m/s: {ab_[ab_.v0 == 0.1].slope_deg.min():g}°)",
      "presentation/data/terrain_tip_sim.csv (the team's simulation data)")
N.add("tip_guard_no_flip_deg", float(gd_tip.slope_deg.max()), "deg", f"no tip up to {gd_tip.slope_deg.max():g}°",
      f"MuJoCo: stops through the tip guard never tipped ({int(gd_tip.tipped.sum())} of {len(gd_tip)} cases; slopes up to {gd_tip.slope_deg.max():g}°)",
      "presentation/data/terrain_tip_sim.csv")
raw = (C.ROOT / "presentation/data/history_tests_raw.txt").read_text()
m = re.search(r"fused RMS ([\d.]+) cm", raw)
N.add("artag_fused_rms_cm", float(m.group(1)), "cm", f"{m.group(1)} cm", "AR-tag + odometry fusion on synthetic images and simulated "
      "odometry (sim/test_artag.py; never used on the robot)", cite("presentation/data/history_tests_raw.txt", "fused RMS"))

# ================================================================== simulation
N.topic("Simulation benchmarks", "Re-run for this site with the team's code; Gen A = Nov 22-24 (full-size star, v1 policies), "
                                 "Gen B = Dec 9 (half-size star).")
gb = BEN[(BEN.generation == "B") & (BEN.path_set == "50 held-out paths")].set_index(["sim", "controller_key"]).mean_rms_cm
for ck in ("lab8", "lab8_tuned", "pp", "pp_tuned", "rl_lab8_dec9", "rl_lab8_op", "rl_lab8_smo", "rl_pp_dec9", "rl_pp_op", "rl_pp_smo",
           "rl_lab8_v5", "rl_pp_v5", "rl_pure"):
    N.add(f"heldout50.{ck}", [float(gb[("MuJoCo", ck)]), float(gb[("delay 50 ms", ck)]), float(gb[("real-like", ck)])], "cm",
          f"MuJoCo {F.cm3(gb[('MuJoCo', ck)])} · delay 50 ms {F.cm3(gb[('delay 50 ms', ck)])} · real-like {F.cm(gb[('real-like', ck)])} cm",
          f"{S(ck)}, mean over the 50 held-out paths" + (" (computed for this site; not in the team's table)" if ck in ("rl_lab8_v5", "rl_pp_v5", "rl_pure") else ""),
          DD + "sim_benchmark.csv (17_sim_benchmarks.py); results/classical_vs_rl.md:9-20")
for ck in ("lab8", "pp", "rl_pure", "rl_lab8_v1", "rl_pp_v1"):
    N.add(f"gen_a_mujoco.{ck}", float(gd[("MuJoCo", ck)]), "cm", f"{F.cm(gd[('MuJoCo', ck)])} cm", f"{S(ck)}, MuJoCo, mean over the 4 "
          "shared paths (full star)", DD + "sim_benchmark.csv; results/controllers_compare.md:9-15")
gr = BEN[BEN.path_set == "100 held-out paths"].set_index("controller_key")
for base, res in (("lab8", "rl_lab8_v1"), ("pp", "rl_pp_v1")):
    N.add(f"residual_gain.{base}", [float(gr.loc[base, "mean_rms_cm"]), float(gr.loc[res, "mean_rms_cm"])], "cm",
          f"{F.cm(gr.loc[base, 'mean_rms_cm'])} → {F.cm(gr.loc[res, 'mean_rms_cm'])} cm, better on {int(gr.loc[res, 'lower_than_base_paths'])} of 100 paths",
          f"{S(base)} vs {S(res)} on 100 held-out paths (MuJoCo)", DD + "sim_benchmark.csv; results/residual_check.md:26,58")
sl = BEN[(BEN.generation == "B") & (BEN.path_set == "4 slow paths")].set_index(["sim", "controller_key"]).mean_rms_cm
N.add("sim_order_of_magnitude", [float(gb[("MuJoCo", "lab8")]), float(gb[("MuJoCo", "rl_lab8_dec9")])], "cm",
      f"{F.cm3(gb[('MuJoCo', 'lab8')])} vs {F.cm3(gb[('MuJoCo', 'rl_lab8_dec9')])} cm ({F.ratio(gb[('MuJoCo', 'lab8')] / gb[('MuJoCo', 'rl_lab8_dec9')])})",
      "Lab 8 vs RL+Lab 8 Dec 9 in MuJoCo, 50 held-out paths: learning wins by an order of magnitude in the training simulator "
      f"(slow paths: {F.cm3(sl[('MuJoCo', 'lab8')])} vs {F.cm3(sl[('MuJoCo', 'rl_lab8_op')])} cm for v3)", DD + "sim_benchmark.csv")

rp = read("reproduction")
nm = rp[~rp.matches]
N.add("reproduction", [int(rp.matches.sum()), len(rp)], "cells", f"{int(rp.matches.sum())} of {len(rp)} numbers match; the other "
      f"{len(nm)} differ by at most {nm.abs_diff.max():.3f} cm", "the team's simulation tables (results/classical_vs_rl.md, "
      "controllers_compare.md, residual_check.md) and Gazebo table (controllers_gazebo.md) compared number by number with this "
      "site's re-run (rounded to the printed digits)", DD + "reproduction.csv (data.py from 17_sim_benchmarks.py, 01_run_metrics.py)")

# ================================================================== training (team files)
N.topic("Training", "From the team's training logs (results/*_training_log.csv) and sim/train_rl.py.")
logs = [("Pure RL (Nov 23)", "results/rl_pure_training_log.csv", None), ("RL+Lab 8 v1 (Nov 24)", "results/rl_lab8_training_log.csv", "6c32ea0"),
        ("RL+PP v1 (Nov 24)", "results/rl_pp_training_log.csv", "6c32ea0"), ("RL+Lab 8 Dec 9", "results/rl_lab8_training_log.csv", None),
        ("RL+PP Dec 9", "results/rl_pp_training_log.csv", None), ("RL+Lab 8 v5 (terrain)", "results/rl_lab8_v5_training_log.csv", None),
        ("RL+PP v5 (terrain)", "results/rl_pp_v5_training_log.csv", None)]
from io import StringIO  # noqa: E402
for name, path, commit in logs:
    d = pd.read_csv(StringIO(git_show(f"{commit}:{path}"))) if commit else pd.read_csv(C.ROOT / path)
    per_iter = int(d.steps.iloc[0])
    robots = per_iter // 32
    vbest = d.val_rms_cm.dropna().min() if "val_rms_cm" in d else np.nan
    N.add(f"training.{name}", [int(d.steps.iloc[-1]), float(d.time_s.iloc[-1] / 60), robots], "steps, min, robots",
          f"{d.steps.iloc[-1] / 1e6:.1f} M steps in {d.time_s.iloc[-1] / 60:.1f} min, {robots} robots in parallel; best validation "
          f"{vbest:.3g} cm", f"{name}: last row of the training log (robots = steps per iteration / 32-step unroll)",
          (f"git show {commit}:{path}" if commit else path) + "; " + cite("sim/train_rl.py", '"--unroll", type=int, default=32'))
hw = ("README at 3add3bf: pure RL 50M steps on a GPU (~15 min); v1 20M steps on a laptop CPU (~25 min each); "
      "the hardware of the Dec 9 and v5 runs is not logged")
N.add("training_hardware", hw, "", hw, "what the team wrote about where training ran",
      "git show 3add3bf:README.md (lines 86-87)")
pol = np.load(C.POLICY["rl_lab8_smo"])
nparam = sum(pol[f"W{i}"].size + pol[f"b{i}"].size for i in range(int(pol["n_layers"])))
N.add("policy_parameters", int(nparam), "parameters", f"{nparam:,}", "actor network of a residual policy (25 inputs -> 256 -> 256 -> 2)",
      "policies/rl_lab8_smo.npz (counted by canonical_numbers.py)")

# ================================================================== tests, code, timing
N.topic("Tests, code size and timing")
hf = pd.read_csv(C.ROOT / "presentation/data/history_facts.csv").set_index("key").value
N.add("team_code_lines", int(hf["code_nonblank"]), "lines", f"{int(hf['code_nonblank']):,} non-blank lines in {int(hf['code_files'])} files",
      "the team's code at 346746b (Dec 9), excluding the course-provided planner", cite("presentation/data/history_facts.csv", "code_nonblank"))
N.add("team_commits", int(hf["commits"]), "commits", f"{int(hf['commits'])} commits", "team commits Nov 19 - Dec 9 (3 git identities)",
      cite("presentation/data/history_facts.csv", "commits,"))
site_lines = sum(sum(1 for ln in p.read_text().splitlines() if ln.strip()) for p in sorted(C.HERE.glob("*.py")))
N.add("site_analysis_lines", site_lines, "lines", f"{site_lines:,} non-blank lines", "the website's own analysis scripts (website/analysis/*.py), "
      "written for this site", "website/analysis/*.py (counted by canonical_numbers.py)")
N.add("tests", 4, "scripts", "4 test scripts, all pass", "sim/test_controller_parity.py, test_rl_parity.py, test_node_offline.py, "
      "test_artag.py (re-run by the team on Dec 10: all PASS)", cite("presentation/data/history_tests_raw.txt", "PASS"))
sec = {m.group(1): m.group(2) for m in re.finditer(r"### (test_\w+)\.py.*?\n(.*?)(?=\n### |\Z)", raw, re.S)}
cp = max(float(x) for x in re.findall(r"(\d\.\d+e[-+]\d+)", sec["test_controller_parity"]))
rl_checks = {ln.split(" ")[0]: [float(x) for x in re.findall(r"(\d\.\d+e[-+]\d+)", ln)]
             for ln in sec["test_rl_parity"].splitlines() if re.match(r"\d", ln)}
rl_strict = max(v for k in ("1.", "1b.", "1c.", "3a.") for v in rl_checks[k])     # limit 1e-9 (sim/test_rl_parity.py)
rl_tables = (max(rl_checks["2."]), max(rl_checks["3b."]))                           # limit 1e-4
pairs = re.findall(r"^(\w+)\s+(.*)$", sec["test_node_offline"], re.M)
flat_d, terr_d = [], []
for name, rest in pairs:
    nums = re.findall(r"([\d.]+) / ([\d.]+)", rest)
    if not nums:
        continue
    d = max(abs(float(a) - float(b)) for a, b in nums)
    (terr_d if "terrain" in name else flat_d).append(d)
N.add("parity_controllers", cp, "", f"{cp:.2g} (limit 1e-9)", "largest difference between the node's NumPy controllers and the "
      "simulator's JAX controllers (sim/test_controller_parity.py)", cite("presentation/data/history_tests_raw.txt", "### test_controller_parity"))
N.add("parity_rl", rl_strict, "", f"{rl_strict:.2g} (limit 1e-9); shared reference tables {rl_tables[0]:.2g} and {rl_tables[1]:.2g} "
      "(limit 1e-4)", "largest difference between the node's and the simulator's RL policy network, observations and pure pursuit "
      "(sim/test_rl_parity.py checks 1, 1b, 1c, 3a); the look-ahead and centre-reference tables (checks 2 and 3b) are compared "
      "to 1e-4",
      cite("presentation/data/history_tests_raw.txt", "### test_rl_parity"))
N.add("node_offline", [max(flat_d), max(terr_d)], "cm", f"{max(flat_d):.1e} cm (flat controllers), {max(terr_d):.1e} cm (terrain controllers); "
      "limit 0.01 cm", f"largest difference between the whole ROS node run offline and the simulator, RMS error, {len(flat_d)} flat + "
      f"{len(terr_d)} terrain controllers x 4 paths (sim/test_node_offline.py)", cite("presentation/data/history_tests_raw.txt", "### test_node_offline"))
lp_ = FK.loc["loop period median (s)", "value"]
N.add("control_period_s", float(lp_), "s", f"{float(lp_) * 1000:.0f} ms (20 Hz)", "median interval between logged ticks of the real runs "
      f"(per-run standard deviation, median {FK.loc['loop period, per-run standard deviation, median over runs (ms)', 'value']} ms)",
      DD + "facts.csv (13_odom_timing_stats.py)")
cc = CC.set_index("component").us_per_call
N.add("compute_per_step_us", {k: float(v) for k, v in cc.items()}, "µs",
      f"Lab 8 {cc.iloc[0]:.1f} µs, pure pursuit {cc.iloc[1]:.0f} µs, residual RL step {cc.iloc[4]:.0f} µs (+ {cc.iloc[3]:.0f} µs look-ahead)",
      f"one call of the node's NumPy code on {CC.machine.iloc[0]} (not the lab PC); the control period is 50 ms",
      DD + "compute_cost.csv (19_compute_cost.py)")

# ================================================================== story check
PLAN = []


def plan(claim, status, canonical, note=""):
    PLAN.append(dict(claim=claim, status=status, canonical=canonical, note=note))


g = lambda k: N.get(k)["display"]  # noqa: E731
plan("2048 robots in parallel", "confirmed", g("training.RL+Lab 8 Dec 9"), "pure RL used 4096; v1 2048")
plan("50 M steps in ~15 min", "confirmed with a nuance", f"{g('training.RL+Lab 8 Dec 9')}; {g('training.Pure RL (Nov 23)')}",
     "the README (3add3bf) says pure RL trained on a GPU in ~15 min; the hardware of the Dec 9 runs is not logged")
plan("161 logged runs over 7 days (110 min)", "confirmed", f"{g('real_runs')} runs, {g('real_days')} days, {g('real_minutes')}")
plan("In simulation, learning wins by an order of magnitude", "confirmed", g("sim_order_of_magnitude"))
plan("best smooth controller: residual RL on Lab 8, late poses (v4): ≈1.0 cm median vs ≈1.4 cm for plain Lab 8",
     "confirmed, add RL+PP v4", f"RL+Lab 8 v4 {g('median_slow_flat_rl_lab8_smo')}; RL+PP v4 {g('median_slow_flat_rl_pp_smo')}; Lab 8 {g('median_slow_flat_lab8')}",
     "RL+PP v4 has a slightly lower median but jitters like pure pursuit (0.045); RL+Lab 8 v4 is the smoothest (0.014). Both v4 are ≈1.0 cm.")
plan("inside the 2.6× run-to-run spread", "corrected", f"{g('repeat_spread')} (median worst/best, {N.get('repeat_spread')['n']} configurations)",
     "2.6× (2.59) counts the 3 floor-uncertain runs as flat; with the website's floor rule it is 2.3×")
plan("1–2 runs per controller and path", "confirmed", g("configurations"))
plan("Real ÷ MuJoCo ranges from ≈1.6× (pure pursuit) to ≈1000× (RL + Lab 8 Dec 9)", "confirmed",
     f"{g('real_over_mujoco_min')} to {g('real_over_mujoco_max')}", "median of run-by-run ratios, slow paths, flat floor")
plan("Smooth, low-gain controllers degrade least", "confirmed", f"PP {g('real_over_mujoco.pp')}, RL+PP v4 {g('real_over_mujoco.rl_pp_smo')}, "
     f"RL+Lab 8 v4 {g('real_over_mujoco.rl_lab8_smo')}, Lab 8 {g('real_over_mujoco.lab8')}")
plan("Spearman ≈ 0.1 (MuJoCo) vs ≈ 0.7 (identified)", "confirmed", f"MuJoCo {g('spearman_error.mujoco')}; identified {g('spearman_error.identified')}")
plan("robot responds ≈150 ms after a command (MuJoCo ≈25 ms, Gazebo ≈80 ms)", "confirmed",
     f"{g('response_delay_ms.real_unsaturated')} unsaturated; {g('response_delay_ms.real_flat')} all flat; MuJoCo {g('response_delay_ms.sim_mujoco')}; Gazebo {g('response_delay_ms.gazebo')}")
plan("≈6 % speed shortfall (robot reaches ≈94 % of commanded speed)", "confirmed with a nuance",
     f"speed gain {g('speed_gain_unsaturated')} (4 fits), turn gain {g('turn_gain_unsaturated')} (13 fits)", "the identified model uses 0.94")
plan("wheel speed cap ≈0.19 m/s; nominal paths need up to 0.25 m/s", "confirmed", f"{g('real_wheel_top_speed')}; peak need {g('paths_peak_wheel_need')}; "
     f"> 0.19 m/s {g('paths_need_over_0p19')}")
plan("Gazebo 0.1 s clock artefact (controller effectively 10 Hz)", "confirmed", g("gazebo_rows_per_tick"))
plan("jitter reverses 1.1–1.8 times/s; heading wobble ≈3° vs ≈1°", "confirmed", f"{g('jitter_reversals_chattering')}; wobble {g('heading_wobble')}")
plan("≈1 Hz limit cycle", "confirmed", g("jitter_peak_hz"))
plan("chatterers ≈0.10–0.16 rad/s per step; Lab 8 and v4 ≈0.015; pure pursuit ≈0.04", "confirmed",
     f"{g('jitter_chattering_range')}; Lab 8 {g('jitter.lab8')}, RL+Lab 8 v4 {g('jitter.rl_lab8_smo')}; PP {g('jitter.pp')}, RL+PP v4 {g('jitter.rl_pp_smo')}")
plan("Tuned Lab 8 (k ≈ 8.4) tolerates ≈0.19 s of delay vs ≈1.6 s for k = 1", "confirmed (rule of thumb)", g("delay_margin_s"))
plan("fresh-pose residuals pinned at the band edge 44–80 % of the time", "confirmed", g("residual_at_edge"))
plan("identified model reproduces the jitter (log-correlation 0.98; MuJoCo 0.03)", "confirmed",
     f"identified {g('jitter_prediction.identified')}; MuJoCo {g('jitter_prediction.mujoco')}")
plan("removing only the delay removes the chatter", "confirmed", f"tuned Lab 8 {g('ablation.no_delay_jitter.lab8_tuned')}; RL+Lab 8 v3 {g('ablation.no_delay_jitter.rl_lab8_op')}")
plan("tuning/selection used a 50 ms-delay simulator, which showed no chatter", "corrected (not for all)",
     f"tuned Lab 8 {g('jitter_delay50_sim.lab8_tuned')}, v3 {g('jitter_delay50_sim.rl_lab8_op')}, Dec 9 {g('jitter_delay50_sim.rl_lab8_dec9')} "
     f"(delay 50 ms model), but RL+PP v3 {g('jitter_delay50_sim.rl_pp_op')}",
     "most of the controllers that chattered on the robot were smooth in that model; RL+PP v3 chattered in it too")
plan("v4: jitter 0.153 → 0.014 on the robot at similar accuracy; all v4 slow runs reached the goal", "confirmed",
     f"v3 {g('jitter.rl_lab8_op')} → v4 {g('jitter.rl_lab8_smo')}; v4 slow runs {g('v4_slow_goals')} reached the goal")
plan("chattering group median 4.6 cm, 23 % missed the goal vs 1.4 cm, 3 % for the smooth group", "corrected (smooth median)",
     f"chattering {g('jitter_group.chattering')}; smooth {g('jitter_group.smooth')}",
     "1.4 cm (1.37) counted the 3 floor-uncertain runs; with the floor rule the smooth median is 1.33 cm")
plan("at each tip the robot's centre must reverse (≈17 % of the time)", "confirmed", g("centre_reverses_star"))
plan("pure pursuit falls ≈10 cm behind along the path and has almost no speed headroom", "confirmed",
     f"{g('pp_falls_behind_star')}; headroom {g('pp_speed_headroom_star')}")
plan("90 % of its squared error is along-track", "confirmed", g("pp_star_along_share"))
plan("MuJoCo, half star: 5.33 vs 0.73 cm", "confirmed", g("lab8_vs_pp.sim_mujoco.star"))
plan("On smooth paths most of the remaining gap is the 5 cm lookahead floor", "confirmed", g("lookahead_floor_sine"))
plan("PP asks for > 0.19 m/s on 25 % of ticks (Lab 8: 1.6 %)", "confirmed", g("pp_wheel_demand"))
plan("3 of 12 real pure-pursuit runs diverged", "confirmed", f"{g('missed_goal.pp')} missed the goal (Lab 8: {g('missed_goal.lab8')}, both on the Dec 6 full star)")
plan("pure pursuit tolerates delay (barely changes from 0 to 150 ms; Lab 8 degrades)", "confirmed", g("delay_tolerance"))
plan("the gap shrinks from ≈5× in MuJoCo to ≈1.2× in the real median", "corrected", f"MuJoCo {g('pp_over_lab8_mujoco')}; for the "
     f"same runs as the real medians {g('pp_over_lab8_mujoco_same_runs')}; real {g('pp_over_lab8_real')}",
     "1.2× pooled flat and uneven runs and counted the floor-uncertain runs (presentation/data/real_scorecard.csv: 1.985 / 1.685); "
     "on the website's basis (slow paths, flat floor) it is 1.8×")
plan("abrupt stops flip from 11°, guarded stops never up to 17°", "confirmed", f"{g('tip_abrupt_flip_deg')}; {g('tip_guard_no_flip_deg')}")
plan("AR-tag localisation, synthetic test: 1.58 cm fused", "confirmed", g("artag_fused_rms_cm"))
plan("40 slow runs on the uneven floor; error higher in 20 of 30 cells (weak evidence)", "confirmed", f"{g('real_runs_uneven')} runs; {g('uneven_cells_worse')}")
plan("best real run 0.61 cm", "confirmed", g("best_real_run_cm"))

# ================================================================== do not quote
DNQ = [
    (cite("LAB_GUIDE.md", "| `rl_pp` | 0.31 | 0.26 | 1.16 | 0.39 | 0.53 |"), "slow-path real-like row for rl_pp: 0.31 / 0.26 / 1.16 / 0.39, mean 0.53",
     "that row is the replaced Nov 24 (v1) policy; after the Dec 9 retrain results/classical_vs_rl.md:78 gives 0.42 / 0.37 / 1.23 / 0.45, mean 0.62"),
    (cite("LAB_GUIDE.md", "Lab 8 0.43 / 0.51, pure pursuit") + "-267", "half-star 'MuJoCo RMS': Lab 8 0.43, pure pursuit 5.35",
     "these are ideal-unicycle values; MuJoCo gives 0.73 / 5.33 (results/classical_vs_rl.md:26,31; docs/data/lab8_vs_pp.csv)"),
    (cite("README.md", "12 deg or more") + "; " + cite("ros2_ws/src/tb3_tracking/tb3_tracking/tip_guard.py", ">= 12 deg"),
     "an abrupt stop from 0.2 m/s flips the robot on any downhill of 12 deg or more", f"the team's own MuJoCo stop test gives {flip:g}° "
     "(presentation/data/terrain_tip_sim.csv)"),
    (cite("ros2_ws/src/tb3_tracking/tb3_tracking/tip_guard.py", "~0.4 m/s^2"), "'~0.4 m/s^2 at 15 deg'",
     "the guard's own model gives 0.58 m/s^2 without its margin and 0.27 m/s^2 with the 3 mm margin"),
    (cite("SYSTEM_SUMMARY.md", "best course score"), "residual RL on pure pursuit 'has the best course score of all controllers (2.77)'",
     "true only among the RL rows of that (smoke-test) table"),
    (cite("SYSTEM_SUMMARY.md", "nothing ran on the"), "'nothing ran on the robot'", "stale for the flat-floor controllers (40 uneven-floor "
     "runs on Dec 9); still true for the terrain controllers, v5, the tip guard and AR tags"),
    (cite("README.md", "Tuned gains live in"), "'Tuned gains live in policies/tuned_gains.json'", "that file was never committed"),
    ("results/classical_vs_rl.md:13,18", "rows rl_lab8 / rl_pp as 'v1'", "those rows are the Dec 9 retrain (policies replaced in 338e6a2)"),
    (cite("presentation/notes/real.md", "with the MuJoCo mean 0.15"), "Spearman 0.15 (MuJoCo)", "0.15 used rounded simulator values; "
     f"the re-run gives {F.num(rk.loc['mujoco', 'error_spearman'])} (docs/data/sim_rank.csv)"),
    ("presentation/data/real_scorecard.csv", "slow-path medians such as Lab 8 1.685, PP 1.985, RL+Lab 8 v4 1.115",
     "they pool the flat and uneven floors and include the floor-uncertain runs; the website's results table is flat floor only"),
    ("results/gazebo_v3.md, results/gazebo_v4.md (and runs/gazebo jitter)", "Gazebo jitter 'per 50 ms step' (e.g. 0.284, 0.336)",
     "Gazebo logged 2 rows per 0.1 s tick, so these are per logged row, not comparable with the robot's per-50 ms jitter; compare "
     "per 0.1 s (docs/data/jitter_gazebo_vs_real.csv). The v3/v4 Gazebo logs are not in the repository."),
    ("runs/real/eight_lab8.gif", "a GIF of Lab 8 on the figure-eight", "it shows the pure-RL run eight_rl_20261123-172949 (5.45 cm)"),
    ("sim/compare_ros_runs.py (re-run today)", "its simulator numbers for the residual-RL rows and the star rows",
     "it loads today's (Dec 9) policy files and the half-size star, not what ran on Nov 24"),
]

# ================================================================== definitions that differ
DIFF = [
    ("Floor of 3 Lab 8 sine_slow runs (Dec 8 15:35-15:37)",
     "fig_real.py keeps them in the flat set but flags them (counted: Lab 8 slow flat 1.67 cm, n = 9; left out: 1.36 cm, n = 6)",
     f"Website rule: left out of every flat-floor and uneven-floor statistic, listed in runs.csv as floor = flat-uncertain. Lab 8: "
     f"{g('median_slow_flat_lab8')} (with them: {N.get('slow_flat.lab8_incl_uncertain')['display']}). The rule also changes the "
     f"repeat spread (2.3× vs 2.6×) and the smooth-group median (1.33 vs 1.37 cm)."),
    ("Jitter time base", "real logs: one row per 50 ms; Gazebo logs: 2 rows per 0.1 s simulated tick; the team's Gazebo jitter is per "
     "logged row", "Website: real jitter per 50 ms step; Gazebo compared with the robot only per 0.1 s (jitter_gazebo_vs_real.csv)."),
    ("Policy versions", "logged names rl_lab8 / rl_pp mean v1 before Dec 9 12:34 and the Dec 9 retrain after; _op = v3, _smo = v4 "
     "(_v3 / _v4 are the same files); results/classical_vs_rl.md rl_lab8 / rl_pp = Dec 9", "Website: labels from style.controller_meta "
     "with RETRAIN_CUTOFF, verified for all 113 RL runs by offline replay (policy_replay.csv)."),
    ("Real ÷ MuJoCo", "run-by-run median (feedback sheet, this site); real median ÷ MuJoCo mean of the 4 slow paths (real-robot sheet "
     "table C: Lab 8 9×); per path", "Website: median over runs of (run RMS ÷ the simulated RMS of the same path)."),
    ("Simulator prediction in the results table", "mean over the 4 slow paths (T3, real.md) vs path-matched",
     "Website: path-matched (median over the controller's runs of the simulated RMS on each run's path); sim_rank.csv gives the rank "
     "agreement both ways."),
    ("Spearman rank agreement", "0.12 (re-run) vs 0.15 (presentation, rounded md values) for MuJoCo; 0.55 real-like in both",
     "Website: the re-run (sim_rank.csv)."),
    ("Lab 8 vs PP on the robot", "1.2× (presentation scorecard: flat + uneven, uncertain runs included), 1.5× (flat, uncertain included), "
     "1.8× (flat, rule)", f"Website: {g('pp_over_lab8_real')} (slow paths, flat floor)."),
    ("Error decomposition of pure pursuit on the half star", "feedback sheet (MuJoCo, all rows): mean along −3.31 cm, contour 1.74 cm; "
     "simulation sheet (moving rows): −3.75 / 1.69; controllers sheet (ideal unicycle): along 5.02 of 5.35 cm RMS, contour 1.80",
     "Website: lab8_vs_pp.csv (04_pp_vs_lab8.py) for environment comparisons; lab8_vs_pp_ideal.csv for the ideal-unicycle mechanism."),
    ("Response delay", "150 ms (unsaturated runs, IQR 150–160), 150 ms (all flat fits), 155 ms (all 62 flat + uneven fits), 175 ms "
     "(uneven)", "Website: ≈150 ms (plant_id.csv)."),
    ("The team's real-like model vs the identified model", "real-like: 50 ms delay + 0.18 s first-order wheel lag + 0.19 m/s cap; identified: "
     "150 ms pure delay + 50 ms lag, 94 % speed, 0.19 m/s cap", "Different shapes: a lag smooths an oscillation, a pure delay does not."),
    ("Uneven vs flat", "presentation: 6 of 10 controllers worse (pooled per controller); this site: 20 of 30 controller x path cells",
     "Website: cells (uneven_vs_flat.csv); weak evidence either way."),
    ("Wheel speed limits", "0.22 m/s command clip; ≈0.19 m/s real top speed; 0.228 m/s MuJoCo cap; Gazebo no cap",
     "Website: say which one."),
    ("'Reached the goal'", "a run ends 'goal reached' if the error is below 5 cm after the path ends", "Not a measure of accuracy: all 11 "
     "pure-RL runs reached the goal at 5.45–17.58 cm RMS."),
    ("Training time", "README (3add3bf): pure RL ~15 min on a GPU; logs: 12.4 min (pure RL, 4096 robots), 15.6–15.9 min (Dec 9, 2048 robots, "
     "hardware not logged)", "Website: quote the logged minutes and say the Dec 9 hardware is not recorded."),
]

# ================================================================== write
meta = dict(generated=str(date.today()), by="website/analysis/canonical_numbers.py",
            rules=["Real-robot errors are wheel-odometry measurements (no ground truth).",
                   "Floor rule: the 3 floor-uncertain Lab 8 sine_slow runs are left out of every floor statistic.",
                   "Number style: cm with 2 decimals (1 at >= 10 cm); jitter in rad/s per 50 ms step, 3 decimals; percentages as "
                   "integers (1 decimal below 10 %); a real minus sign and an en dash for ranges."])
out = dict(**meta, topics=N.topics, story_check=PLAN, do_not_quote=[dict(where=a, says=b, instead=c) for a, b, c in DNQ],
           definitions_differ=[dict(what=a, sources=b, website_rule=c) for a, b, c in DIFF])
(C.NUMBERS / "numbers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


def md_esc(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


L = ["# Canonical numbers for the website", "",
     f"Generated by `website/analysis/canonical_numbers.py` on {meta['generated']} from `docs/data/*.csv` (made by the scripts in "
     "`website/analysis/`, which only read the repository) and from the team files cited. Machine-readable copy: "
     "`website/data/numbers.json`. The website's pages quote these numbers.", "",
     "Rules: " + " ".join(meta["rules"]), "",
     "Contents: " + " · ".join(t["topic"] for t in N.topics) + " · Story check · Do not quote · Definitions that differ", ""]
for t in N.topics:
    L += [f"## {t['topic']}", ""]
    if t["intro"]:
        L += [t["intro"], ""]
    L += ["| key | value | definition | n | source |", "|---|---|---|---|---|"]
    for x in t["numbers"]:
        L.append(f"| `{x['key']}` | {md_esc(x['display'])} | {md_esc(x['definition'])} | {'' if x['n'] is None else x['n']} | "
                 f"{md_esc(x['source'])} |")
    L.append("")
L += ["## Story check", "", "The key claims of the site's story as first drafted, each checked against the data. 'corrected' = the "
      "pages use the canonical value, not the draft's.", "", "| draft says | status | canonical value | note |", "|---|---|---|---|"]
for p in PLAN:
    L.append(f"| {md_esc(p['claim'])} | {p['status']} | {md_esc(p['canonical'])} | {md_esc(p['note'])} |")
L += ["", "## Do not quote", "", "Stale or misleading numbers in the team's documents.", "", "| where | says | instead |", "|---|---|---|"]
for a, b_, c in DNQ:
    L.append(f"| {md_esc(a)} | {md_esc(b_)} | {md_esc(c)} |")
L += ["", "## Definitions that differ between sources", "", "| what | sources say | website rule |", "|---|---|---|"]
for a, b_, c in DIFF:
    L.append(f"| {md_esc(a)} | {md_esc(b_)} | {md_esc(c)} |")
(C.NUMBERS / "numbers.md").write_text("\n".join(L) + "\n")
print(f"wrote website/data/numbers.json and numbers.md: {sum(len(t['numbers']) for t in N.topics)} numbers in {len(N.topics)} topics, "
      f"{len(PLAN)} story checks ({sum(p['status'].startswith('corrected') for p in PLAN)} corrected), {len(DNQ)} do-not-quote, "
      f"{len(DIFF)} definition notes")
