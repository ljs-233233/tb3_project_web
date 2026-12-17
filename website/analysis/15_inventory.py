"""Inventory of the logged runs: headline counts, sessions, repeatability and failures.

Reads .cache/out/run_metrics.csv (01_run_metrics.py). Every count is over the run logs in runs/
(the repo may not hold every run that was driven: LAB_GUIDE.md:279-280 allowed deleting bad runs,
and one session of 20 runs was added and deleted again in git, commits cea76c5 / 8e3f3eb).
Floor rule used everywhere on the website: the 3 Lab 8 sine_slow runs of Dec 8 15:35-15:37 whose
floor is uncertain (fig_real.py FLOOR_UNCERTAIN) are counted as real runs but left out of every
flat-floor and uneven-floor statistic; the Lab 8 star_slow run filed in runs/real on Dec 9 20:23
counts as uneven floor (its IMU matches the uneven runs; fig_real.py UNEVEN_BY_IMU).
Run time: a few seconds.
Out: .cache/out/headline.csv (statistic, value), sessions.csv, repeatability.csv, failures.csv
"""
import sys

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

R = C.read_out("run_metrics.csv")
R["when"] = pd.to_datetime(R["when"])
R["goal"] = R.end_reason.eq("goal reached")
real = R[R.env != "gazebo"].copy()
gz = R[R.env == "gazebo"]
H = []


def add(key, value, unit, definition):
    H.append(dict(key=key, value=value, unit=unit, definition=definition))


add("real_runs", len(real), "runs", "real-robot run logs in runs/{ros,real,slower_real,slow_uneven}")
add("real_runs_flat", int(real.floor.isin(["flat", "flat-uncertain"]).sum()), "runs",
    "real runs filed as flat floor (includes the 3 floor-uncertain runs)")
add("real_runs_flat_certain", int((real.floor == "flat").sum()), "runs", "flat-floor runs, floor-uncertain runs excluded")
add("real_runs_floor_uncertain", int((real.floor == "flat-uncertain").sum()), "runs", "Lab 8 sine_slow, Dec 8 15:35-15:37")
add("real_runs_uneven", int((real.floor == "uneven").sum()), "runs", "Dec 9 uneven-floor runs (39 in runs/slow_uneven + 1 by IMU)")
add("gazebo_runs", len(gz), "runs", "runs/gazebo (Nov 24, 5 controllers x 4 paths)")
days = sorted(real.when.dt.date.unique())
add("real_days", len(days), "days", "distinct dates of real runs: " + ", ".join(f"{d:%b} {d.day}" for d in days))
add("real_first_day", f"{days[0]:%Y-%m-%d}", "date", "first real run")
add("real_last_day", f"{days[-1]:%Y-%m-%d}", "date", "last real run")
add("real_minutes", round(real.run_s.sum() / 60, 2), "min", "sum of logged run durations (run_duration_s), real runs")
add("real_distance_m", round(real.distance_m.sum(), 1), "m",
    "sum over real runs of the robot centre's path length by odometry (whole log)")
add("real_goal", int(real.goal.sum()), "runs", "real runs that ended 'goal reached'")
add("real_goal_flat", int(real[real.floor.isin(["flat", "flat-uncertain"])].goal.sum()), "runs",
    "goal reached, flat floor (incl. floor-uncertain)")
add("real_goal_uneven", int(real[real.floor == "uneven"].goal.sum()), "runs", "goal reached, uneven floor")
add("real_no_goal", int((~real.goal).sum()), "runs", "real runs that ended 'settle time over'")
add("gazebo_goal", int(gz.goal.sum()), "runs", "Gazebo runs that reached the goal")
add("real_controller_versions", int(real.ckey.nunique()), "versions",
    "controller versions driven on the robot: " + ", ".join(C.SHORT[k] for k in C.ORDER if k in set(real.ckey)))
add("real_paths", int(real.path.nunique()), "paths", "physical paths driven on the robot: " + ", ".join(sorted(real.path.unique())))
add("real_slow_runs", int((real.speed == "slow").sum()), "runs", "real runs on the slow paths (flat + uneven + uncertain)")
add("real_slow_flat_runs", int(((real.speed == "slow") & (real.floor == "flat")).sum()), "runs",
    "real runs on the slow paths, flat floor, floor-uncertain excluded")
best = real.loc[real.rms_cm.idxmin()]
add("best_real_run_cm", round(best.rms_cm, 2), "cm", f"lowest RMS of any real run: {best.run_id} ({best.label})")
add("worst_real_run_cm", round(real.rms_cm.max(), 2), "cm", f"highest RMS: {real.loc[real.rms_cm.idxmax(), 'run_id']}")
add("pose_source_odom_runs", int((real.pose_source == "odom").sum()), "runs",
    "real runs whose log records pose_source (all say 'odom'; the older logs have no such field)")
assert set(real.pose_source.dropna().unique()) <= {"odom"}
add("gifs", int(R.gif.fillna("").astype(bool).sum()), "files", "run GIF animations in runs/ (each maps to one logged run)")

# ---------------------------------------------------------------- sessions
ses = (real.groupby("session", sort=False)
       .agg(first=("when", "min"), last=("when", "max"), runs=("run_id", "size"), median_rms_cm=("rms_cm", "median"),
            best_rms_cm=("rms_cm", "min"), worst_rms_cm=("rms_cm", "max"), goals=("goal", "sum"),
            paths=("path", lambda s: ", ".join(sorted(set(s)))),
            controllers=("ckey", lambda s: ", ".join(C.SHORT[k] for k in C.ORDER if k in set(s))))
       .sort_values("first").reset_index())
ses["date"] = ses["first"].dt.strftime("%Y-%m-%d")
ses["first"] = ses["first"].dt.strftime("%H:%M")
ses["last"] = ses["last"].dt.strftime("%H:%M")
ses["floor"] = np.where(ses.session.str.contains("uneven"), "uneven", "flat")
ses.to_csv(C.OUT / "sessions.csv", index=False, float_format="%.8g")
add("real_sessions", len(ses), "sessions", "sessions = date (+ speed on Dec 8, + floor on Dec 9)")

# ---------------------------------------------------------------- repeatability
def repeat_table(q, floor_col):
    g = (q.groupby(["ckey", "path", floor_col])
         .agg(runs=("run_id", "size"), min_cm=("rms_cm", "min"), median_cm=("rms_cm", "median"),
              max_cm=("rms_cm", "max"), goals=("goal", "sum"), sessions=("session", "nunique"),
              run_ids=("run_id", lambda s: ";".join(s)))
         .reset_index())
    g["worst_over_best"] = g.max_cm / g.min_cm
    return g


q = real[real.floor != "flat-uncertain"]
rep = repeat_table(q, "floor")
rep.insert(1, "label", rep.ckey.map(C.SHORT))
rep.to_csv(C.OUT / "repeatability.csv", index=False, float_format="%.8g")
multi = rep[rep.runs >= 2]
add("configurations", len(rep), "configurations", "controller version x physical path x floor, real runs (floor-uncertain excluded)")
add("configurations_single_run", int((rep.runs == 1).sum()), "configurations", "configurations run once")
add("configurations_3plus", int((rep.runs >= 3).sum()), "configurations", "configurations run 3 or more times")
add("repeat_configurations", len(multi), "configurations", "configurations run 2 or more times")
add("repeat_median_ratio", round(float(multi.worst_over_best.median()), 2), "x",
    "median over configurations run 2+ times of (worst RMS / best RMS)")
add("repeat_2x_or_more", int((multi.worst_over_best >= 2).sum()), "configurations",
    "configurations run 2+ times whose worst run is 2x the best or more")
sf = rep[(rep.floor == "flat") & rep.path.str.endswith("_slow")]
add("slow_flat_configurations", len(sf), "configurations", "slow paths, flat floor")
add("slow_flat_configurations_single", int((sf.runs == 1).sum()), "configurations", "slow flat configurations run once")
add("slow_flat_configurations_3plus", int((sf.runs >= 3).sum()), "configurations", "slow flat configurations run 3+ times")
# the team's own definition keeps the floor-uncertain runs in the flat set (presentation/data/real_repeatability.csv)
real2 = real.assign(floor2=np.where(real.floor == "uneven", "uneven", "flat"))
rep2 = repeat_table(real2, "floor2")
m2 = rep2[rep2.runs >= 2]
add("repeat_median_ratio_incl_uncertain", round(float(m2.worst_over_best.median()), 2), "x",
    f"same, floor-uncertain runs counted as flat ({len(m2)} configurations; the presentation's definition)")
add("repeat_configurations_incl_uncertain", len(m2), "configurations", "configurations run 2+ times, uncertain runs counted as flat")
add("repeat_2x_or_more_incl_uncertain", int((m2.worst_over_best >= 2).sum()), "configurations",
    "configurations run 2+ times whose worst run is 2x the best or more, uncertain runs counted as flat")
add("configurations_incl_uncertain", len(rep2), "configurations", "configurations, uncertain runs counted as flat")
add("configurations_single_run_incl_uncertain", int((rep2.runs == 1).sum()), "configurations", "configurations run once, uncertain runs counted as flat")
add("configurations_3plus_incl_uncertain", int((rep2.runs >= 3).sum()), "configurations", "configurations run 3+ times, uncertain runs counted as flat")

# ---------------------------------------------------------------- failures
F = real[~real.goal].sort_values("when")
F = F[["run_id", "session", "floor", "path", "ckey", "label", "family", "rms_cm", "final_cm", "stale_max_streak",
       "saturated_pct", "wheel019"]]
F.to_csv(C.OUT / "failures.csv", index=False, float_format="%.8g")
add("failed_pp_family", int(F.family.isin(["pp", "rl_pp"]).sum()), "runs",
    "runs that missed the goal and used pure pursuit or RL + pure pursuit")
add("failed_slow", int(F.path.str.endswith("_slow").sum()), "runs", "missed-goal runs on slow paths")
add("failed_nominal", int((~F.path.str.endswith("_slow")).sum()), "runs", "missed-goal runs on nominal paths")
for ck in ("lab8", "pp", "pp_tuned"):
    g = real[real.ckey == ck]
    add(f"runs_{ck}", len(g), "runs", f"real runs of {C.SHORT[ck]} (all paths and floors)")
    add(f"failed_{ck}", int((~g.goal).sum()), "runs", f"real runs of {C.SHORT[ck]} that missed the goal")
pd.DataFrame(H).to_csv(C.OUT / "headline.csv", index=False)
print(pd.DataFrame(H)[["key", "value", "unit"]].to_string())
print(ses[["session", "date", "first", "last", "runs", "median_rms_cm", "goals"]].to_string())
