"""Publish the analysis: write every docs/data/*.csv and the page that documents them
(website/pages/data.html, rendered to docs/data/index.html by website/build.py).

Each CSV is built from the intermediate results in .cache/out/ (scripts 01-19) and described
by one schema entry below (what one row is, every column with unit and definition, which script
made it, caveats). The page is generated from the same schema, so the documentation always
matches the files. Tables on the website (tables.py) and the canonical numbers (canonical_numbers.py)
read only these CSVs.
Run time: a few seconds.
"""
import sys

sys.dont_write_bytecode = True
import html  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common as C  # noqa: E402

C.DOCS_DATA.mkdir(parents=True, exist_ok=True)
R = C.read_out("run_metrics.csv")
SIMS_ALL = pd.concat([C.read_out("sim_metrics_all.csv"), C.read_out("sim_metrics_identified.csv")], ignore_index=True)
SIM = SIMS_ALL.set_index(["sim", "ckey", "path"])
SIM_LABEL = {"ideal": "ideal unicycle", "mujoco": "MuJoCo", "gzlate": "Gazebo-like stand-in", "delay50": "delay 50 ms model",
             "reallike": "real-like model", "reallike_d2": "real-like, 100 ms delay", "reallike_d3": "real-like, 150 ms delay",
             "reallike_d4": "real-like, 200 ms delay", "identified": "identified model",
             "identified_b": "identified model, variant b (100 ms delay + 100 ms lag)"}
CODE = "{{root}}code/website__analysis__%s.html"
DATASETS = []          # schema entries, in page order


def label(ck):
    return C.SHORT.get(ck, ck)


def dataset(name, title, row, scripts, columns, frame, caveats="", about=""):
    cols = [c[0] for c in columns]
    assert list(frame.columns) == cols, (name, [c for c in frame.columns if c not in cols], [c for c in cols if c not in frame.columns])
    DATASETS.append(dict(name=name, title=title, row=row, scripts=scripts, columns=columns, frame=frame, caveats=caveats,
                         about=about))


def med(s):
    s = pd.Series(s).dropna()
    return float(s.median()) if len(s) else np.nan


# ================================================================== runs.csv
rep = C.read_out("policy_replay.csv").set_index("run_id")
q = R.copy()
q["sort_env"] = (q.env == "gazebo").astype(int)
q = q.sort_values(["sort_env", "when", "path", "ckey"])
runs = pd.DataFrame({
    "run_id": q.run_id, "folder": "runs/" + q.folder, "start_time": q.when.fillna(""), "session": q.session,
    "env": np.where(q.env == "gazebo", "gazebo", "real"), "floor": q.floor, "path": q.path, "speed": q.speed,
    "controller": q.controller, "controller_key": q.ckey, "family": q.family, "label": q.label,
    "policy_file": q.policy_file.fillna(""), "policy_blob": q.run_id.map(rep.best_blob).fillna(""),
    "policy_replay_max_diff": q.run_id.map(rep.best_max),
    "rms_cm": q.rms_cm, "max_cm": q.max_cm, "final_cm": q.final_cm,
    "reached_goal": q.end_reason.eq("goal reached"), "end_reason": q.end_reason, "duration_s": q.run_s,
    "ref_duration_s": q.ref_s, "distance_m": q.distance_m, "jitter_rad_s_per_step": q.jit_rows,
    "jitter_per_0p1s_rad_s": q.jit_100ms, "turn_reversals_per_s": q.w_rev_rate, "heading_wobble_deg": q.heading_wobble_deg,
    "at_limit_pct": q.saturated_pct, "wheel_ge_0p19_pct": q.wheel019, "odom_stall_pct": q.stale_pct,
    "odom_longest_freeze_s": np.where(q.env == "gazebo", np.nan, q.freeze_max_s),
    "gif": q.gif.fillna(""), "replay_mp4": q.replay_mp4.fillna("")})
dataset("runs", "Every logged run", "one run of the ROS 2 tracking node: 161 on the real robot, 20 in Gazebo",
        ["01_run_metrics.py", "14_policy_replay.py"],
        [("run_id", "", "log file name without extension (runs/&lt;folder&gt;/&lt;run_id&gt;.csv and .json); "
                        "real-robot names end with the local start time, Gazebo names have no time"),
         ("folder", "", "folder of the log in the repository"),
         ("start_time", "local time", "start of the run, from the log name (lab PC clock); empty for Gazebo"),
         ("session", "", "the run's session: date, plus speed (nominal / slow) or floor (flat / uneven); Gazebo"),
         ("env", "", "real = the TurtleBot3 Burger; gazebo = Gazebo Classic 11 with the same ROS 2 node"),
         ("floor", "", "flat, uneven, flat-uncertain (3 Lab 8 sine_slow runs filed as flat but "
                       "committed with a deleted uneven-floor session; left out of every floor statistic) or sim (Gazebo)"),
         ("path", "", "physical reference path: eight, sine, spiral, star (half size, 1.36 × 0.91 m), star_round, star_full "
                      "(2.7 × 1.8 m), or a slow copy *_slow (no wheel needs more than 0.17 m/s)"),
         ("speed", "", "nominal (full-speed paths) or slow"),
         ("controller", "", "controller name as logged by the node (rl_lab8_v3 and rl_lab8_op are the same file, etc.)"),
         ("controller_key", "", "controller with the RL policy version resolved: lab8, lab8_tuned, pp, pp_tuned, rl_pure, "
                                "rl_lab8_v1 / _v2 / _dec9 / _op (v3) / _smo (v4), rl_pp_v1 / _dec9 / _op / _smo"),
         ("family", "", "lab8, pp (pure pursuit), rl_lab8, rl_pp (residual RL on Lab 8 / on pure pursuit) or rl (pure RL)"),
         ("label", "", "short name used in the website's tables"),
         ("policy_file", "", "policy file name the node logged (RL runs only)"),
         ("policy_blob", "", "first 7 characters of the git blob id of the policy file that reproduces this run's logged "
                             "commands (offline replay; RL runs only)"),
         ("policy_replay_max_diff", "m/s or rad/s", "largest difference between the logged command and the replayed one, "
                                                    "over all steps (RL runs only; the log rounds to 1e-5)"),
         ("rms_cm", "cm", "RMS distance between the tracked point (0.10 m ahead of the wheel axle) and the reference point "
                          "at the same time, over the reference duration; measured with the robot's wheel odometry "
                          "(equals the node's logged offset_point_rms_err_cm)"),
         ("max_cm", "cm", "largest tracking error over the reference duration"),
         ("final_cm", "cm", "tracking error on the last logged row (after the settle phase)"),
         ("reached_goal", "", "True if the run ended 'goal reached' (error below 5 cm after the path ended)"),
         ("end_reason", "", "goal reached, or settle time over (the error was still above 5 cm 3 s after the path ended)"),
         ("duration_s", "s", "logged run duration (path plus settling)"),
         ("ref_duration_s", "s", "duration of the reference path"),
         ("distance_m", "m", "path length of the robot centre by odometry, whole log"),
         ("jitter_rad_s_per_step", "rad/s per step", "mean absolute change of the turn-rate command between consecutive "
                                                     "logged rows (our jitter); real robot: one row per 50 ms tick; "
                                                     "Gazebo: 2 rows per 0.1 s simulated tick, so not comparable"),
         ("jitter_per_0p1s_rad_s", "rad/s", "mean absolute change of the applied turn-rate command over 0.1 s "
                                            "(comparable between the real robot and Gazebo)"),
         ("turn_reversals_per_s", "1/s", "sign reversals of the turn-rate command per second (hysteresis +-0.1 rad/s)"),
         ("heading_wobble_deg", "deg", "RMS of the odometry heading minus its 1 s moving average: the visible side-to-side wobble"),
         ("at_limit_pct", "%", "share of logged rows with |v| >= 0.2199 m/s or |omega| >= 2.0 rad/s (the node's saturated_pct, "
                               "whole log)"),
         ("wheel_ge_0p19_pct", "%", "share of control ticks (reference duration) where the command asks a wheel for 0.19 m/s or "
                                    "more (|v -+ 0.08 omega|), the real robot's measured top speed"),
         ("odom_stall_pct", "%", "share of moving ticks (|v_cmd| > 0.02 m/s) whose pose is identical to the previous tick's: "
                                 "no new odometry arrived (real robot only)"),
         ("odom_longest_freeze_s", "s", "longest stretch of the whole log (path and settling) in which no new pose arrived while "
                                        "the robot was commanded to move: number of repeated-pose ticks × 50 ms (real robot only)"),
         ("gif", "", "our live-plot GIF of this run in the repository, if one exists (each GIF shows the last run of "
                     "its configuration, except runs/slower_real/spiral_rl_lab8_v4.gif: the first of two)"),
         ("replay_mp4", "", "the website's MP4 replay of that GIF (path relative to the site root)")],
        runs,
        caveats="Errors are what the robot's own wheel odometry measured (no ground truth: no run used the AR-tag pose). "
                "LAB_GUIDE.md:279-280 allowed deleting bad runs, so the logs may not hold every run that was driven; one "
                "session of 20 uneven-floor Lab 8 runs was added and deleted again in git (cea76c5, 8e3f3eb) and is not here.")

# ================================================================== sessions.csv
ses = C.read_out("sessions.csv")
ses = pd.DataFrame({"session": ses.session, "date": ses.date, "first_run": ses["first"], "last_run": ses["last"],
                    "floor": ses.floor, "runs": ses.runs, "goals": ses.goals, "median_rms_cm": ses.median_rms_cm,
                    "best_rms_cm": ses.best_rms_cm, "worst_rms_cm": ses.worst_rms_cm, "paths": ses.paths,
                    "controllers": ses.controllers})
dataset("sessions", "Real-robot sessions", "one session on the real robot", ["15_inventory.py"],
        [("session", "", "the run's session: date, plus speed or floor"), ("date", "", "YYYY-MM-DD"),
         ("first_run", "local time", "start of the first run (HH:MM)"), ("last_run", "local time", "start of the last run"),
         ("floor", "", "flat or uneven"), ("runs", "runs", "logged runs"), ("goals", "runs", "runs that reached the goal"),
         ("median_rms_cm", "cm", "median RMS tracking error of the session's runs"), ("best_rms_cm", "cm", "lowest RMS"),
         ("worst_rms_cm", "cm", "highest RMS"), ("paths", "", "paths driven"), ("controllers", "", "controller versions driven")],
        ses, caveats="Sessions differ in paths and controllers, so session medians show a trend, not a controlled comparison. "
                     "The 3 floor-uncertain runs are in the slow flat-floor session.")

# ================================================================== repeatability.csv
rp = C.read_out("repeatability.csv")
rp = pd.DataFrame({"controller_key": rp.ckey, "label": rp.label, "path": rp.path, "floor": rp.floor, "runs": rp.runs,
                   "min_rms_cm": rp.min_cm, "median_rms_cm": rp.median_cm, "max_rms_cm": rp.max_cm,
                   "worst_over_best": rp.worst_over_best, "goals": rp.goals, "sessions": rp.sessions, "run_ids": rp.run_ids})
dataset("repeatability", "Repeat runs of the same configuration",
        "one configuration = controller version × physical path × floor on the real robot", ["15_inventory.py"],
        [("controller_key", "", "controller version (see runs.csv)"), ("label", "", "short name"), ("path", "", "physical path"),
         ("floor", "", "flat or uneven (floor-uncertain runs left out)"), ("runs", "runs", "number of runs"),
         ("min_rms_cm", "cm", "best run"), ("median_rms_cm", "cm", "median run"), ("max_rms_cm", "cm", "worst run"),
         ("worst_over_best", "x", "worst RMS / best RMS (1 for a single run)"), ("goals", "runs", "runs that reached the goal"),
         ("sessions", "sessions", "how many sessions the runs come from"), ("run_ids", "", "the runs, ';'-separated")],
        rp, caveats="Most configurations were run once or twice, so a single comparison can only resolve differences larger "
                    "than the typical repeat spread (median worst/best of the configurations run 2+ times; see facts.csv).")

# ================================================================== real_slow_flat.csv (THE results table)
QF = R[(R.env == "real_flat") & (R.speed == "slow") & (R.floor == "flat")]
rows = []
for ck in [k for k in C.ORDER if k in set(QF.ckey)]:
    g = QF[QF.ckey == ck]
    paths = ", ".join(f"{p} {n}" for p, n in g.path.value_counts().reindex(C.SLOW).dropna().astype(int).items())
    row = dict(family=C.family_of(ck), controller_key=ck, label=label(ck), long_label=C.LONG[ck], runs=len(g),
               goals=int((g.end_reason == "goal reached").sum()), median_rms_cm=g.rms_cm.median(), min_rms_cm=g.rms_cm.min(),
               max_rms_cm=g.rms_cm.max(), median_jitter_rad_s_per_step=g.jit_mean.median(),
               min_jitter_rad_s_per_step=g.jit_mean.min(), max_jitter_rad_s_per_step=g.jit_mean.max(),
               chatters=bool(g.jit_mean.median() > 0.06), median_wheel_ge_0p19_pct=g.wheel019.median(), paths=paths)
    for s in ("mujoco", "gzlate", "delay50", "reallike", "identified"):
        pred = np.array([SIM.loc[(s, ck, p), "rms_cm"] for p in g.path])
        row[f"{s}_pred_cm"] = float(np.median(pred))
        row[f"real_over_{s}"] = float(np.median(g.rms_cm.values / pred))
    rows.append(row)
RSF = pd.DataFrame(rows)
sim_cols = []
for s, lab in (("mujoco", "MuJoCo"), ("gzlate", "the Gazebo-like stand-in"), ("delay50", "the delay 50 ms model"),
               ("reallike", "our real-like model"), ("identified", "the identified model")):
    sim_cols += [(f"{s}_pred_cm", "cm", f"prediction by {lab}: median over this controller's runs of the simulated RMS on "
                                         "each run's path (same controller version, same path)"),
                 (f"real_over_{s}", "x", f"median over runs of (real RMS / {lab}'s RMS on the same path); computed run by run, "
                                         "so it is not the quotient of the two median columns")]
dataset("real_slow_flat", "Results table: real robot, slow paths, flat floor",
        "one controller version: all its real-robot runs on the four slow paths on the flat floor (Dec 8–9)",
        ["01_run_metrics.py", "02_sim_rollouts.py", "07_identified_model.py", "data.py"],
        [("family", "", "controller family"), ("controller_key", "", "controller version (see runs.csv)"),
         ("label", "", "short name"), ("long_label", "", "full name used on the website"),
         ("runs", "runs", "number of runs"), ("goals", "runs", "runs that reached the goal"),
         ("median_rms_cm", "cm", "median RMS tracking error of the runs (odometry)"), ("min_rms_cm", "cm", "best run"),
         ("max_rms_cm", "cm", "worst run"),
         ("median_jitter_rad_s_per_step", "rad/s per step", "median over runs of the turn-command jitter (mean |change| per 50 ms)"),
         ("min_jitter_rad_s_per_step", "rad/s per step", "smallest run jitter"),
         ("max_jitter_rad_s_per_step", "rad/s per step", "largest run jitter"),
         ("chatters", "", "True if the median jitter is above 0.06 rad/s per step (the chattering controllers are all at "
                          "0.098 or more, the smooth ones at 0.045 or less)"),
         ("median_wheel_ge_0p19_pct", "%", "median over runs of the share of ticks asking a wheel for >= 0.19 m/s"),
         ("paths", "", "slow paths driven and number of runs on each")] + sim_cols,
        RSF, caveats="Odometry-measured; 1–7 runs per controller (1–2 per path), so differences smaller than the repeat "
                     "spread cannot be ranked. Floor-uncertain runs are left out (Lab 8 has 3 more sine_slow runs whose floor "
                     "is uncertain: 12.0, 4.78 and 4.31 cm). The simulations start the robot exactly on the path and use the "
                     "true pose; the real runs start wherever the robot stood.")

# ================================================================== sim_to_real_by_path.csv
BP = C.read_out("s2r_by_path.csv")
BP.insert(1, "label", BP.ckey.map(label))
BP.insert(3, "speed", np.where(BP.path.str.endswith("_slow"), "slow", "nominal"))
BP = BP.rename(columns={"ckey": "controller_key", "gazebo_log_cm": "gazebo_cm", "real_flat_goal": "real_flat_goals",
                        "real_uneven_goal": "real_uneven_goals", "identified_b_cm": "identified_b_cm"})
s2r_cols = [("controller_key", "", "controller version"), ("label", "", "short name"), ("path", "", "physical path"),
            ("speed", "", "nominal or slow")]
for s in ("ideal", "mujoco", "gzlate", "delay50", "reallike", "reallike_d2", "identified", "identified_b"):
    s2r_cols.append((f"{s}_cm", "cm", f"simulated RMS, {SIM_LABEL[s]} (same controller version and path; robot starts on the path)"))
s2r_cols += [("gazebo_cm", "cm", "RMS of the one Gazebo run of this controller and path, if any"),
             ("real_flat_n", "runs", "real runs on the flat floor (floor-uncertain runs left out)"),
             ("real_flat_median_cm", "cm", "median RMS of those runs"), ("real_flat_min_cm", "cm", "best"),
             ("real_flat_max_cm", "cm", "worst"), ("real_flat_goals", "runs", "runs that reached the goal"),
             ("real_uneven_n", "runs", "real runs on the uneven floor"), ("real_uneven_median_cm", "cm", "median RMS"),
             ("real_uneven_min_cm", "cm", "best"), ("real_uneven_max_cm", "cm", "worst"),
             ("real_uneven_goals", "runs", "runs that reached the goal"),
             ("real_over_mujoco", "x", "real flat median / MuJoCo"), ("real_over_reallike", "x", "real flat median / real-like model"),
             ("real_over_identified", "x", "real flat median / identified model"),
             ("gazebo_over_mujoco", "x", "Gazebo run / MuJoCo")]
dataset("sim_to_real_by_path", "Simulators vs the robot, per controller and path",
        "one controller version on one path: every simulator's prediction, the Gazebo run and the real runs",
        ["02_sim_rollouts.py", "07_identified_model.py", "08_sim2real.py"], s2r_cols, BP[[c[0] for c in s2r_cols]],
        about="Simulators: ideal unicycle (kinematic, wheels capped at 0.228 m/s); MuJoCo (the MJX Burger the RL policies were "
              "trained on); Gazebo-like stand-in (MuJoCo with the controller run twice per 0.1 s on a 50 ms-old pose, as we "
              "described Gazebo's timing in sim/tune_rl.py); delay 50 ms model (1-step command delay, "
              "25 ms wheel lag: the model the tuning and checkpoint selection used); our real-like model (1-step delay, "
              "0.18 s wheel lag, wheels capped at 0.19 m/s); real-like with 100 ms delay; the identified model (fitted to the "
              "robot logs for this site: 150 ms delay, 50 ms lag, wheels reach 0.94 of the command, 0.19 m/s cap) and its "
              "variant b (100 ms delay, 100 ms lag).",
        caveats="Rows exist for every controller-path pair that ran on the robot or in Gazebo. Ratios here use the real "
                "median; real_slow_flat.csv gives run-by-run ratios.")

# ================================================================== sim_rank.csv
RK = C.read_out("s2r_rank.csv")
JP = C.read_out("jitter_prediction.csv")
rk = RK.merge(JP, on="sim", how="outer", suffixes=("_err", "_jit"))
# rank agreement with the path-matched predictions of real_slow_flat.csv (controllers with >= 3 runs)
from scipy.stats import spearmanr  # noqa: E402
keep = RSF[RSF.runs >= 3]
pm = []
for s in rk.sim:
    if f"{s}_pred_cm" in RSF:
        rho, p = spearmanr(keep.median_rms_cm, keep[f"{s}_pred_cm"])
        pm.append((rho, p))
    else:
        preds = [med([SIM.loc[(s, ck, pth), "rms_cm"] for pth in QF[QF.ckey == ck].path]) for ck in keep.controller_key]
        rho, p = spearmanr(keep.median_rms_cm, preds)
        pm.append((rho, p))
rank = pd.DataFrame({"sim": rk.sim, "sim_label": rk.sim.map(SIM_LABEL), "controllers": rk.n_controllers_err,
                     "error_spearman": rk.spearman_rho_err, "error_p_value": rk.p_value,
                     "error_spearman_path_matched": [x[0] for x in pm], "error_p_value_path_matched": [x[1] for x in pm],
                     "jitter_log_corr": rk.log_corr, "jitter_spearman": rk.spearman_rho_jit})
order = ["mujoco", "ideal", "delay50", "gzlate", "reallike", "reallike_d2", "identified", "identified_b"]
rank = rank.set_index("sim").loc[order].reset_index()
dataset("sim_rank", "Does a simulator rank the controllers like the robot does?",
        "one simulator: agreement between its predictions and the real robot over the controllers with 3 or more slow-path "
        "runs on the flat floor", ["08_sim2real.py", "data.py"],
        [("sim", "", "simulator key"), ("sim_label", "", "simulator"), ("controllers", "controllers", "controllers compared (10)"),
         ("error_spearman", "", "Spearman rank correlation between each controller's real median RMS and the simulator's mean "
                                "RMS over the 4 slow paths"),
         ("error_p_value", "", "p-value of that correlation"),
         ("error_spearman_path_matched", "", "the same with the path-matched prediction of real_slow_flat.csv"),
         ("error_p_value_path_matched", "", "its p-value"),
         ("jitter_log_corr", "", "Pearson correlation of log(simulated jitter) and log(real median jitter); simulated jitter = "
                                 "median over the 4 slow paths"),
         ("jitter_spearman", "", "Spearman rank correlation of the same")],
        rank, caveats="10 controllers only: with n = 10 a Spearman correlation needs about 0.64 to reach p < 0.05.")

# ================================================================== nominal_ladder.csv
nom = BP[BP.speed == "nominal"].copy()
lad = pd.DataFrame({"controller_key": nom.controller_key, "label": nom.label, "path": nom.path, "ideal_cm": nom.ideal_cm,
                    "mujoco_cm": nom.mujoco_cm, "gazebo_cm": nom.gazebo_cm, "reallike_cm": nom.reallike_cm,
                    "identified_cm": nom.identified_cm, "real_n": nom.real_flat_n, "real_median_cm": nom.real_flat_median_cm,
                    "real_min_cm": nom.real_flat_min_cm, "real_max_cm": nom.real_flat_max_cm, "real_goals": nom.real_flat_goals,
                    "real_over_mujoco": nom.real_flat_median_cm / nom.mujoco_cm,
                    "real_over_gazebo": nom.real_flat_median_cm / nom.gazebo_cm, "gazebo_over_mujoco": nom.gazebo_cm / nom.mujoco_cm})
lad["real_n"] = lad.real_n.fillna(0).astype(int)
lad["real_goals"] = lad.real_goals.fillna(0).astype(int)
dataset("nominal_ladder", "Full-speed paths: ideal model, MuJoCo, Gazebo, robot",
        "one controller version on one full-speed path", ["02_sim_rollouts.py", "07_identified_model.py", "08_sim2real.py", "data.py"],
        [("controller_key", "", "controller version"), ("label", "", "short name"), ("path", "", "path (star_full = the 2.7 × 1.8 m star "
                                                                                                  "driven on Nov 19 and Dec 6 and in Gazebo)"),
         ("ideal_cm", "cm", "ideal unicycle (kinematic, wheel cap 0.228 m/s)"), ("mujoco_cm", "cm", "MuJoCo"),
         ("gazebo_cm", "cm", "the one Gazebo run, if any"), ("reallike_cm", "cm", "our real-like model"),
         ("identified_cm", "cm", "the identified model"), ("real_n", "runs", "real runs (flat floor)"),
         ("real_median_cm", "cm", "median RMS of the real runs"), ("real_min_cm", "cm", "best real run"),
         ("real_max_cm", "cm", "worst real run"), ("real_goals", "runs", "real runs that reached the goal"),
         ("real_over_mujoco", "x", "real median / MuJoCo"), ("real_over_gazebo", "x", "real median / Gazebo"),
         ("gazebo_over_mujoco", "x", "Gazebo / MuJoCo")],
        lad, caveats="The full-speed paths ask a wheel for more than the real robot's ≈0.19 m/s for much of the path, so "
                     "every controller is speed-limited on the robot; MuJoCo caps the wheels at 0.228 m/s and Gazebo does not "
                     "cap them. The first-version rl_lab8 / rl_pp rows use the first policy files (the version the robot ran on these paths).")

# ================================================================== sim_benchmark.csv
GA = C.read_out("bench_gen_a.csv")
GR = C.read_out("bench_residual.csv")
GB = C.read_out("bench_gen_b.csv")
BL = {"lab8_k8": "Lab 8, k = 8", "pp_best": "PP (0.4 s, 8 /s)"}
SRC_A = "results/controllers_compare.md:9-29"
bench = []
for (sim, ck), g in GA.groupby(["sim", "ckey"], sort=False):
    bench.append(dict(generation="A", path_set="4 shared paths (full star)", sim=sim, controller_key=ck,
                      label=BL.get(ck, label(ck)), paths=len(g), mean_rms_cm=g.rms_cm.mean(), worst_max_cm=g.max_cm.max(),
                      mean_contour_cm=g.contour_cm.mean(), mean_at_limit_pct=g.sat_pct.mean(), mean_jitter_rad_s_per_step=np.nan,
                      lower_than_base_paths=np.nan, team_file=SRC_A))
gzr = R[R.env == "gazebo"]
for ck, g in gzr.groupby("ckey", sort=False):
    bench.append(dict(generation="A", path_set="4 shared paths (full star)", sim="Gazebo (logged runs)", controller_key=ck,
                      label=label(ck), paths=len(g), mean_rms_cm=g.rms_cm.mean(), worst_max_cm=g.max_cm.max(),
                      mean_contour_cm=np.nan, mean_at_limit_pct=g.saturated_pct.mean(), mean_jitter_rad_s_per_step=np.nan,
                      lower_than_base_paths=np.nan, team_file="results/controllers_gazebo.md:9-15"))
base_of = {"rl_lab8_v1": "lab8", "rl_pp_v1": "pp"}
for sub, gsub in [("100 held-out paths", GR)] + [(f"100 held-out paths: {f} (20)", gg) for f, gg in GR.groupby("family", sort=False)]:
    for ck, g in gsub.groupby("ckey", sort=False):
        low = np.nan
        if ck in base_of:
            b = gsub[gsub.ckey == base_of[ck]].set_index("path").rms_cm
            low = int((g.set_index("path").rms_cm < b.loc[g.path]).sum())
        bench.append(dict(generation="A", path_set=sub, sim="MuJoCo", controller_key=ck, label=label(ck), paths=len(g),
                          mean_rms_cm=g.rms_cm.mean(), worst_max_cm=np.nan, mean_contour_cm=np.nan, mean_at_limit_pct=np.nan,
                          mean_jitter_rad_s_per_step=np.nan, lower_than_base_paths=low, team_file="results/residual_check.md:12-58"))
for (ps, sim, ck), g in GB.groupby(["path_set", "sim", "ckey"], sort=False):
    in_md = ck not in ("rl_lab8_v5", "rl_pp_v5", "rl_pure")
    bench.append(dict(generation="B", path_set=ps, sim=sim, controller_key=ck, label=label(ck), paths=len(g),
                      mean_rms_cm=g.rms_cm.mean(), worst_max_cm=g.max_cm.max(), mean_contour_cm=g.contour_cm.mean(),
                      mean_at_limit_pct=g.sat_pct.mean(), mean_jitter_rad_s_per_step=g.jitter.mean(), lower_than_base_paths=np.nan,
                      team_file="results/classical_vs_rl.md:9-80" if in_md else "computed for this site"))
BEN = pd.DataFrame(bench)
dataset("sim_benchmark", "Simulation benchmarks (re-run)",
        "one controller in one simulator on one set of paths (mean over the paths)", ["17_sim_benchmarks.py", "data.py"],
        [("generation", "", "A = the earliest benchmarks (full-size star, first-version policies, pure RL); B = the final comparison "
                            "(half-size star, Optuna-tuned classical gains, rl_lab8, rl_pp and the _op and _smo policies; v5 and pure RL added here)"),
         ("path_set", "", "which paths: the shared test paths, the slow paths, or held-out random paths never trained on "
                          "(Gen B's 50 held-out paths were used to pick the settings of the _op and _smo policies, never to fit weights or gains)"),
         ("sim", "", "MuJoCo (Gen B: contact solver capped at 4 iterations, as in training), ideal unicycle (with or without "
                     "the wheel cap), unicycle with 50/100/150 ms command delay + 25 ms lag, real-like model, or the logged "
                     "Gazebo runs"),
         ("controller_key", "", "controller (lab8_k8 = Lab 8 with k = 8; pp_best = pure pursuit 0.4 s, 8 /s, the best of a "
                                "40-pair grid)"),
         ("label", "", "short name"), ("paths", "paths", "number of paths in the mean"),
         ("mean_rms_cm", "cm", "mean over the paths of the RMS tracking error"),
         ("worst_max_cm", "cm", "largest error on any path"), ("mean_contour_cm", "cm", "mean contour (path-shape) error"),
         ("mean_at_limit_pct", "%", "mean share of steps with v or omega at the limit"),
         ("mean_jitter_rad_s_per_step", "rad/s per step", "mean turn-command jitter (Gen B only)"),
         ("lower_than_base_paths", "paths", "residual RL rows of the 100 held-out paths: paths where it beat its base controller"),
         ("team_file", "", "our results file that reports the same benchmark (cell-by-cell comparison in "
                           "reproduction.csv), or 'computed for this site'")],
        BEN, caveats="All simulation: the robot starts exactly on the path, sees its true pose and has no odometry error.")

# ================================================================== sim_rollouts.csv
SR = SIMS_ALL.copy()
SR = pd.DataFrame({"sim": SR.sim, "controller_key": SR.ckey, "label": SR.ckey.map(label), "path": SR.path, "rms_cm": SR.rms_cm,
                   "max_cm": SR.max_cm, "contour_cm": SR.contour_cm, "at_limit_pct": SR.sat_pct,
                   "jitter_rad_s_per_step": SR.jit_mean, "turn_reversals_per_s": SR.w_rev_rate, "peak_hz": SR.peak_f,
                   "osc_0p5_2hz_rad_s": SR.mf_rms, "wheel_ge_0p19_pct": SR.wheel019, "v_at_limit_pct": SR.v_lim})
dataset("sim_rollouts", "Every simulated run behind the predictions",
        "one controller version on one path in one simulator", ["02_sim_rollouts.py", "07_identified_model.py"],
        [("sim", "", "simulator key: " + "; ".join(f"{k} = {v}" for k, v in SIM_LABEL.items())),
         ("controller_key", "", "controller version"), ("label", "", "short name"), ("path", "", "path"),
         ("rms_cm", "cm", "RMS tracking error"), ("max_cm", "cm", "largest error"), ("contour_cm", "cm", "contour (path-shape) error"),
         ("at_limit_pct", "%", "steps with v or omega at the limit"),
         ("jitter_rad_s_per_step", "rad/s per step", "mean |change| of the turn command per control step (the Gazebo-like "
                                                     "stand-in: per applied 0.1 s command)"),
         ("turn_reversals_per_s", "1/s", "sign reversals of the turn command per second"),
         ("peak_hz", "Hz", "frequency of the largest spectral peak of the turn command above 0.3 Hz"),
         ("osc_0p5_2hz_rad_s", "rad/s", "RMS amplitude of the turn command between 0.5 and 2 Hz"),
         ("wheel_ge_0p19_pct", "%", "steps asking a wheel for >= 0.19 m/s"), ("v_at_limit_pct", "%", "steps with |v| at 0.22 m/s")],
        SR, caveats="Simulation only. Every run starts with the tracked point on the start of the path, heading along it.")

# ================================================================== jitter.csv
U = C.read_out("residual_usage_runs.csv")
K = C.read_out("sensitivity_runs.csv")
JR = C.read_out("jitter_real_vs_sim.csv").set_index("ckey")
jrows = []
for env, fl in (("real_flat", "flat"), ("real_uneven", "uneven")):
    qq = R[(R.env == env) & (R.speed == "slow") & (R.floor == fl)]
    for ck in [k for k in C.ORDER if k in set(qq.ckey)]:
        g = qq[qq.ckey == ck]
        ids = set(g.run_id)
        u = U[U.run_id.isin(ids)]
        k = K[K.run_id.isin(ids)]
        jrows.append(dict(
            floor=fl, controller_key=ck, label=label(ck), runs=len(g), jitter_median=g.jit_mean.median(),
            jitter_min=g.jit_mean.min(), jitter_max=g.jit_mean.max(), chatters=bool(g.jit_mean.median() > 0.06),
            turn_reversals_per_s=g.w_rev_rate.median(), path_turn_reversals_per_s=g.ref_w_rev_rate.median(),
            osc_0p5_2hz_rad_s=g.mf_rms.median(), above_2hz_share_pct=g.hf_share.median() * 100, peak_hz=g.peak_f.median(),
            heading_wobble_deg=g.heading_wobble_deg.median(), wheel_ge_0p19_pct=g.wheel019.median(),
            v_at_limit_pct=g.v_lim.median(), w_at_limit_pct=g.w_lim.median(), wheel_flips_per_s=g.wheel_flip_rate.median(),
            odom_stall_pct=g.stale_pct.median(),
            residual_band_rad_s=u.dw.iloc[0] if len(u) else np.nan,
            residual_at_edge_pct=u.edge_w_pct.median() if len(u) else np.nan,
            residual_edge_flips_per_s=u.edge_flips_per_s.median() if len(u) else np.nan,
            lateral_gain_median=k.K_lat_med.median(), lateral_gain_p90=k.K_lat_p90.median(),
            rms_median_cm=g.rms_cm.median(), goals=int((g.end_reason == "goal reached").sum()),
            **{f"sim_{s}": (JR.loc[ck, f"sim_{s}"] if ck in JR.index else np.nan)
               for s in ("mujoco", "delay50", "gzlate", "reallike", "reallike_d2", "identified")}))
JT = pd.DataFrame(jrows)
dataset("jitter", "Turn-command jitter by controller (slow paths)",
        "one controller version on one floor: its real-robot runs on the slow paths, with the same metric in the simulators",
        ["01_run_metrics.py", "05_sensitivity.py", "06_residual_usage.py", "08_sim2real.py", "data.py"],
        [("floor", "", "flat or uneven"), ("controller_key", "", "controller version"), ("label", "", "short name"),
         ("runs", "runs", "runs"), ("jitter_median", "rad/s per step", "median over runs of the mean |change| of the turn command "
                                                                       "per 50 ms step"),
         ("jitter_min", "rad/s per step", "smallest run value"), ("jitter_max", "rad/s per step", "largest run value"),
         ("chatters", "", "median jitter above 0.06 rad/s per step"),
         ("turn_reversals_per_s", "1/s", "median sign reversals of the turn command per second (hysteresis +-0.1 rad/s)"),
         ("path_turn_reversals_per_s", "1/s", "the same count on the reference turn rate (what the path itself needs)"),
         ("osc_0p5_2hz_rad_s", "rad/s", "median RMS amplitude of the turn command between 0.5 and 2 Hz (the ≈1 Hz swing)"),
         ("above_2hz_share_pct", "%", "median share of the turn command's variance above 2 Hz"),
         ("peak_hz", "Hz", "median frequency of the largest spectral peak above 0.3 Hz (0.31 = no clear oscillation)"),
         ("heading_wobble_deg", "deg", "median heading wobble (RMS of heading minus its 1 s average)"),
         ("wheel_ge_0p19_pct", "%", "median share of ticks asking a wheel for >= 0.19 m/s"),
         ("v_at_limit_pct", "%", "median share of ticks with |v| at 0.22 m/s"), ("w_at_limit_pct", "%", "median share with |omega| at 2 rad/s"),
         ("wheel_flips_per_s", "1/s", "median direction reversals of a commanded wheel speed per second"),
         ("odom_stall_pct", "%", "median share of moving ticks without a new odometry pose"),
         ("residual_band_rad_s", "rad/s", "residual RL: largest turn correction the policy may add (its band)"),
         ("residual_at_edge_pct", "%", "residual RL: median share of ticks whose turn correction sits at a band edge"),
         ("residual_edge_flips_per_s", "1/s", "residual RL: median edge-to-edge flips of the turn correction per second"),
         ("lateral_gain_median", "rad/s per cm", "median change of the turn command when the robot is moved 1 cm to its left "
                                                 "(re-evaluated on the logged states; Lab 8: −0.10)"),
         ("lateral_gain_p90", "rad/s per cm", "90th percentile of the absolute value of that change (high = switches sharply)"),
         ("rms_median_cm", "cm", "median RMS tracking error"), ("goals", "runs", "runs that reached the goal")]
        + [(f"sim_{s}", "rad/s per step", f"jitter of the same controller in the {SIM_LABEL[s]}, median over the 4 slow paths")
           for s in ("mujoco", "delay50", "gzlate", "reallike", "reallike_d2", "identified")],
        JT, caveats="Floor-uncertain runs left out. The residual-band and lateral-gain columns re-run the node's own code on the "
                    "logged states (they reproduce the logged commands to <= 0.011 rad/s).")

# ================================================================== jitter_groups.csv
JG = C.read_out("jitter_effects_groups.csv")
JG = pd.DataFrame({"group": JG.group, "run_set": np.where(JG.runs == "all", "all slow runs", "floor-uncertain runs left out"),
                   "runs": JG.n, "controllers": JG.controllers.str.split(",").map(lambda xs: ", ".join(label(x) for x in xs)),
                   "jitter_median": JG.jit_median, "rms_median_cm": JG.rms_median_cm, "runs_over_5cm": JG.gt5cm,
                   "runs_over_5cm_pct": JG.gt5cm_pct, "no_goal": JG.no_goal, "no_goal_pct": JG.no_goal_pct,
                   "wheel_ge_0p19_median_pct": JG.wheel019_median, "v_at_limit_median_pct": JG.v_lim_median,
                   "heading_wobble_median_deg": JG.heading_wobble_median_deg,
                   "turn_reversals_median_per_s": JG.w_rev_rate_median, "odom_stall_median_pct": JG.stale_median})
dataset("jitter_groups", "What the chatter costs: smooth vs chattering controllers",
        "one group of controllers, all their real-robot slow-path runs (flat and uneven floor together)", ["10_jitter_effects.py"],
        [("group", "", "smooth = Lab 8, PP, rl_lab8_smo, rl_pp_smo (median jitter <= 0.06); chattering = the tuned classical "
                       "controllers and the v1, Dec 9 and v3 residual policies (>= 0.09)"),
         ("run_set", "", "the website uses the row with the floor-uncertain runs left out"),
         ("runs", "runs", "runs in the group"), ("controllers", "", "controllers in the group"),
         ("jitter_median", "rad/s per step", "median run jitter"), ("rms_median_cm", "cm", "median RMS"),
         ("runs_over_5cm", "runs", "runs with RMS above 5 cm"), ("runs_over_5cm_pct", "%", "share of runs above 5 cm"),
         ("no_goal", "runs", "runs that missed the goal"), ("no_goal_pct", "%", "share that missed the goal"),
         ("wheel_ge_0p19_median_pct", "%", "median share of ticks asking a wheel for >= 0.19 m/s"),
         ("v_at_limit_median_pct", "%", "median share of ticks with |v| at 0.22 m/s"),
         ("heading_wobble_median_deg", "deg", "median heading wobble"),
         ("turn_reversals_median_per_s", "1/s", "median turn-command reversals per second"),
         ("odom_stall_median_pct", "%", "median share of moving ticks without a new pose")],
        JG, caveats="Groups pool different controllers, paths and two floors; the comparison shows association, not cause.")

# ================================================================== jitter_gazebo_vs_real.csv
gzv = []
want = {"lab8": ["eight", "sine", "spiral", "star_full"], "pp": ["sine", "spiral"], "rl_lab8_v1": ["eight", "sine", "spiral"],
        "rl_pp_v1": ["sine", "spiral"], "rl_pure": ["eight", "sine", "spiral", "star_full"]}
for ck, paths in want.items():
    g = R[(R.env == "gazebo") & (R.ckey == ck)]
    rr = R[(R.env != "gazebo") & (R.speed == "nominal") & (R.ckey == ck) & R.path.isin(paths)]
    gzv.append(dict(controller_key=ck, label=label(ck), gazebo_runs=len(g), gazebo_jitter_per_row=g.jit_rows.median(),
                    gazebo_jitter_per_0p1s=g.jit_100ms.median(), gazebo_within_pair_change=g.gz_within_pair_dw.median(),
                    gazebo_turn_reversals_per_s=g.w_rev_rate.median(), gazebo_heading_wobble_deg=g.heading_wobble_deg.median(),
                    gazebo_rms_cm=g.rms_cm.median(), real_runs=len(rr), real_paths=", ".join(sorted(set(rr.path))),
                    real_jitter_per_50ms=rr.jit_mean.median(), real_jitter_per_0p1s=rr.jit_100ms.median(),
                    real_turn_reversals_per_s=rr.w_rev_rate.median(), real_heading_wobble_deg=rr.heading_wobble_deg.median(),
                    real_rms_cm=rr.rms_cm.median()))
GV = pd.DataFrame(gzv)
dataset("jitter_gazebo_vs_real", "Jitter time bases: Gazebo vs the real robot",
        "one controller version: its 4 Gazebo runs and its real runs on the same full-speed paths",
        ["01_run_metrics.py", "data.py"],
        [("controller_key", "", "controller version (the same policy files in Gazebo and on the robot)"), ("label", "", "short name"),
         ("gazebo_runs", "runs", "Gazebo runs (eight, sine, spiral, full star)"),
         ("gazebo_jitter_per_row", "rad/s per row", "median jitter using our original definition: mean |change| between logged rows (2 rows per "
                                                    "0.1 s simulated tick)"),
         ("gazebo_jitter_per_0p1s", "rad/s", "median mean |change| of the applied command per 0.1 s (comparable with the robot)"),
         ("gazebo_within_pair_change", "rad/s", "median |change| between the 2 commands logged for the same 0.1 s tick (same pose: "
                                                "only the policy's memory of its last command differs)"),
         ("gazebo_turn_reversals_per_s", "1/s", "median turn-command reversals per second"),
         ("gazebo_heading_wobble_deg", "deg", "median heading wobble"), ("gazebo_rms_cm", "cm", "median RMS"),
         ("real_runs", "runs", "real runs on the same paths (flat floor, full speed)"), ("real_paths", "", "their paths"),
         ("real_jitter_per_50ms", "rad/s per step", "median jitter per 50 ms tick"),
         ("real_jitter_per_0p1s", "rad/s", "median mean |change| of the command per 0.1 s"),
         ("real_turn_reversals_per_s", "1/s", "median turn-command reversals per second"),
         ("real_heading_wobble_deg", "deg", "median heading wobble"), ("real_rms_cm", "cm", "median RMS")],
        GV, caveats="Gazebo's clock advanced in 0.1 s jumps and the 20 Hz node ran twice per jump on the same pose, so the "
                    "controller effectively ran at 10 Hz there. Compare jitter on the common 0.1 s step only.")

# ================================================================== plant_id.csv
PI = C.read_out("plant_id_summary.csv")
PLAB = {"sim_mujoco": "MuJoCo (simulated runs; built in: ~25 ms servo, no delay)",
        "sim_gzlate": "Gazebo-like stand-in (simulated runs)",
        "sim_delay50": "delay 50 ms model (simulated runs; built in: 50 ms delay + 25 ms lag)",
        "sim_reallike": "real-like model (simulated runs; built in: 50 ms delay + 180 ms lag)",
        "sim_reallike_d3": "real-like model with 150 ms delay (simulated runs; built in: 150 + 180 ms)",
        "gazebo": "Gazebo (logged runs, 10 Hz commands)", "real_flat": "real robot, flat floor (all fitted runs)",
        "real_uneven": "real robot, uneven floor", "real_all": "real robot, both floors (all fitted runs)",
        "real_unsaturated": "real robot, unsaturated runs (a wheel asked for >= 0.19 m/s on < 10% of ticks)"}
order = ["sim_mujoco", "sim_gzlate", "sim_delay50", "sim_reallike", "sim_reallike_d3", "gazebo", "real_flat", "real_uneven",
         "real_all", "real_unsaturated"]
PI = PI.set_index("source").loc[order].reset_index()
PID = pd.DataFrame({"source": PI.source, "source_label": PI.source.map(PLAB), "turn_fits": PI.n,
                    "turn_delay_plus_lag_ms": PI.w_Dtau_med * 1000, "turn_delay_plus_lag_q1_ms": PI.w_Dtau_q1 * 1000,
                    "turn_delay_plus_lag_q3_ms": PI.w_Dtau_q3 * 1000, "turn_delay_ms": PI.w_D_med * 1000,
                    "turn_lag_ms": PI.w_tau_med * 1000, "turn_phase_at_1hz_deg": PI.w_phase1hz_med, "turn_gain": PI.w_G_med,
                    "turn_r2": PI.w_r2_med, "speed_fits": PI.nv, "speed_delay_plus_lag_ms": PI.v_Dtau_med * 1000,
                    "speed_delay_ms": PI.v_D_med * 1000, "speed_lag_ms": PI.v_tau_med * 1000, "speed_gain": PI.v_G_med,
                    "speed_r2": PI.v_r2_med})
dataset("plant_id", "How fast the robot responds: fitted delay, lag and gain",
        "one source of runs (simulated runs with a known answer, Gazebo logs, real-robot logs): medians over the runs whose fit "
        "has r² > 0.8", ["03_plant_id.py"],
        [("source", "", "source key"), ("source_label", "", "what the runs are"), ("turn_fits", "runs", "runs with a turn-rate fit r² > 0.8"),
         ("turn_delay_plus_lag_ms", "ms", "median fitted pure delay + first-order lag, turn command -> odometry heading"),
         ("turn_delay_plus_lag_q1_ms", "ms", "25th percentile"), ("turn_delay_plus_lag_q3_ms", "ms", "75th percentile"),
         ("turn_delay_ms", "ms", "median fitted pure delay"), ("turn_lag_ms", "ms", "median fitted lag time constant"),
         ("turn_phase_at_1hz_deg", "deg", "median phase lag of that model at 1 Hz"),
         ("turn_gain", "", "median achieved / commanded turn rate"), ("turn_r2", "", "median fit quality"),
         ("speed_fits", "runs", "runs with a speed fit r² > 0.8 (windows below 0.16 m/s only)"),
         ("speed_delay_plus_lag_ms", "ms", "median delay + lag, speed command -> odometry distance"),
         ("speed_delay_ms", "ms", "median pure delay (speed)"), ("speed_lag_ms", "ms", "median lag (speed)"),
         ("speed_gain", "", "median achieved / commanded speed"), ("speed_r2", "", "median fit quality (speed)")],
        PID, about="Model per run: robot rate = gain × first-order lag (time constant tau) of the command delayed by D; D on a "
                   "10 ms grid up to 400 ms, tau from 0 to 400 ms, gain by least squares; heading (or distance) increments over "
                   "0.2 s windows. The simulated rows check the method: it recovers the delay each model has built in.",
        caveats="Measured through odometry: D includes the network, the motors and the odometry publication. Saturated runs "
                "cannot turn as commanded, so their gain is low; the unsaturated row is the plant itself.")

# ================================================================== ablation.csv
AB = C.read_out("ablation_summary.csv")
VLAB = {"identified": "identified model (all four effects)", "no_gain_loss": "no speed shortfall (wheels reach 100%)",
        "delay_1": "50 ms delay instead of 150 ms", "no_delay": "no delay", "no_cap": "no 0.19 m/s wheel cap (0.228 m/s)",
        "near_mujoco": "none of them (near MuJoCo: no delay, 25 ms lag, full speed, 0.228 m/s cap)"}
vorder = list(VLAB)
AB["o1"] = AB.ckey.map({k: i for i, k in enumerate(C.ORDER)})
AB["o2"] = AB.sim.map({k: i for i, k in enumerate(vorder)})
AB = AB.sort_values(["o1", "o2"])
ABL = pd.DataFrame({"controller_key": AB.ckey, "label": AB.ckey.map(label), "variant": AB.sim, "variant_label": AB.sim.map(VLAB),
                    "rms_cm": AB.rms_cm, "along_mean_cm": AB.along_mean_cm, "jitter_rad_s_per_step": AB.jit_mean,
                    "wheel_ge_0p19_pct": AB.wheel019, "v_at_limit_pct": AB.v_lim})
dataset("ablation", "Which plant difference causes which part of the gap",
        "one controller in one variant of the identified model (one effect removed at a time), slow paths", ["09_ablation.py"],
        [("controller_key", "", "controller version"), ("label", "", "short name"), ("variant", "", "variant key"),
         ("variant_label", "", "what was changed"), ("rms_cm", "cm", "mean RMS over the 4 slow paths"),
         ("along_mean_cm", "cm", "mean along-track error over the 4 slow paths (negative = behind schedule)"),
         ("jitter_rad_s_per_step", "rad/s per step", "median over the 4 slow paths of the turn-command jitter"),
         ("wheel_ge_0p19_pct", "%", "mean share of steps asking a wheel for >= 0.19 m/s"),
         ("v_at_limit_pct", "%", "mean share of steps with |v| at 0.22 m/s")],
        ABL, caveats="Simulation only (kinematic unicycle). The identified model reproduces the real jitter and most real "
                     "medians, but not the run-away runs.")

# ================================================================== lab8_vs_pp.csv
D = pd.concat([C.read_out("decomp_runs.csv"), C.read_out("decomp_runs_identified.csv")], ignore_index=True)
D["floor_uncertain"] = D.floor_uncertain.fillna(False).astype(bool)
KC = pd.concat([C.read_out("decomp_corners.csv"), C.read_out("decomp_corners_identified.csv")], ignore_index=True)
PPI = C.read_out("pp_internals.csv")
SRC = {"sim_ideal": "ideal unicycle", "sim_mujoco": "MuJoCo", "sim_gzlate": "Gazebo-like stand-in", "sim_reallike": "real-like model",
       "sim_identified": "identified model", "gazebo": "Gazebo (logs)", "real_flat": "real robot, flat floor",
       "real_uneven": "real robot, uneven floor"}
lrows = []
for src in SRC:
    for path in ("eight", "sine", "spiral", "star", "star_round", "star_full", "sine_slow", "spiral_slow", "star_slow",
                 "star_round_slow"):
        for ck in ("lab8", "pp"):
            g = D[(D.source == src) & (D.path == path) & (D.ckey == ck) & (~D.floor_uncertain)]
            if not len(g):
                continue
            kc = KC[(KC.source == src) & (KC.path == path) & (KC.ckey == ck)]
            pi = PPI[PPI.run_id.isin(g.run_id)] if src.startswith("real") else PPI.iloc[0:0]
            w019 = R.set_index("run_id").wheel019.reindex(g.run_id) if src.startswith("real") or src == "gazebo" else pd.Series(dtype=float)
            lrows.append(dict(source=src, source_label=SRC[src], path=path, controller_key=ck, label=label(ck), runs=len(g),
                              rms_cm=g.rms_cm.median(), along_rms_cm=g.along_rms_cm.median(), cross_rms_cm=g.cross_rms_cm.median(),
                              along_mean_cm=g.along_mean_cm.median(), contour_rms_cm=g.contour_rms_cm.median(),
                              along_share_pct=g.along_share.median() * 100, time_lag_s=-g.dt_near_mean_s.median(),
                              tip_peak_err_cm=kc.peak_err_cm.median() if len(kc) else np.nan,
                              tip_peak_contour_cm=kc.peak_contour_cm.median() if len(kc) else np.nan,
                              tip_peak_inside_pct=kc.inside_at_peak.mean() * 100 if len(kc) else np.nan,
                              wheel_ge_0p19_pct=med(w019), pp_backwards_pct=med(pi.backwards_pct) if len(pi) else np.nan,
                              pp_centre_ref_backwards_pct=med(pi.center_ref_backwards_pct) if len(pi) else np.nan,
                              pp_lookahead_median_cm=med(pi.Ld_med_cm) if len(pi) else np.nan,
                              runs_list=";".join(g.run_id) if src.startswith("real") else ""))
LP = pd.DataFrame(lrows)
dataset("lab8_vs_pp", "Lab 8 vs pure pursuit: where the error comes from",
        "Lab 8 or pure pursuit on one path in one environment (simulator, Gazebo logs or real robot; medians over runs)",
        ["04_pp_vs_lab8.py", "data.py"],
        [("source", "", "environment key"), ("source_label", "", "environment"), ("path", "", "path"),
         ("controller_key", "", "lab8 or pp (pure pursuit as built: carrot 0.4 s ahead on the centre path, speed gain 4 /s, "
                                "5 cm lookahead floor, can reverse)"), ("label", "", "short name"), ("runs", "runs", "runs (1 in simulation)"),
         ("rms_cm", "cm", "RMS tracking error"), ("along_rms_cm", "cm", "RMS of the error component along the reference direction"),
         ("cross_rms_cm", "cm", "RMS of the component across it"),
         ("along_mean_cm", "cm", "mean along-track error (negative = the point is behind schedule)"),
         ("contour_rms_cm", "cm", "RMS distance to the nearest point of the path within +-3 s (shape error, ignores timing)"),
         ("along_share_pct", "%", "share of the squared error that is along-track"),
         ("time_lag_s", "s", "mean time the point is behind the reference (time of the nearest path point minus now, negated)"),
         ("tip_peak_err_cm", "cm", "star paths: median over tips of the peak error from 0.5 s before to 3 s after each tip "
                                   "(tip = |reference turn rate| > 0.5 rad/s)"),
         ("tip_peak_contour_cm", "cm", "star paths: the same for the contour error"),
         ("tip_peak_inside_pct", "%", "star paths: share of tips where the largest contour error is on the inside of the turn"),
         ("wheel_ge_0p19_pct", "%", "real and Gazebo: median share of ticks asking a wheel for >= 0.19 m/s"),
         ("pp_backwards_pct", "%", "real pure pursuit runs: median share of ticks commanding reverse"),
         ("pp_centre_ref_backwards_pct", "%", "the share of the same ticks at which the centre reference itself moves backwards"),
         ("pp_lookahead_median_cm", "cm", "real pure pursuit runs: median distance to the carrot (5 cm floor)"),
         ("runs_list", "", "real runs used")],
        LP, caveats="Real errors by odometry; 1–2 real runs per path. The pure-pursuit internals re-run the node's pure_pursuit() "
                    "on the logged poses (they reproduce the logged commands to 0.0007 m/s / 0.011 rad/s).")

# ================================================================== lab8_vs_pp_ideal.csv (+ variants, families, tip trace, error decay)
PIP = C.read_out("pp_ideal_paths.csv")
PIP.insert(2, "label", PIP.ckey.map(label))
PIP = PIP.rename(columns={"ckey": "controller_key", "along_share": "along_share_pct"})
PIP["along_share_pct"] = PIP.along_share_pct * 100
cols_ideal = [("path", "", "path"), ("controller_key", "", "lab8 or pp"), ("label", "", "short name"),
              ("rms_cm", "cm", "RMS tracking error"), ("max_cm", "cm", "largest error"), ("t_max_s", "s", "time of the largest error"),
              ("along_rms_cm", "cm", "RMS along-track error (along the reference's direction of motion)"),
              ("cross_rms_cm", "cm", "RMS cross-track error"), ("contour_rms_cm", "cm", "RMS distance to the nearest path point"),
              ("along_mean_cm", "cm", "mean along-track error (negative = behind)"),
              ("along_share_pct", "%", "share of the squared error that is along-track"),
              ("lag_median_s", "s", "median time lag behind the reference"), ("lag_p95_s", "s", "95th percentile time lag"),
              ("v_cap_pct", "%", "steps with |v| at 0.22 m/s"), ("w_cap_pct", "%", "steps with |omega| at 2 rad/s"),
              ("v_neg_pct", "%", "steps driving backwards"), ("jitter", "rad/s per step", "turn-command jitter"),
              ("ref_speed_max", "m/s", "fastest the tracked point's reference moves on this path"),
              ("Ld_median_cm", "cm", "pure pursuit: median distance to the carrot"), ("Ld_p10_cm", "cm", "10th percentile"),
              ("Ld_p90_cm", "cm", "90th percentile"), ("Ld_below_5cm_pct", "%", "steps with the carrot closer than the 5 cm floor"),
              ("regulated_pct", "%", "steps where the curvature rule |v| <= 2 rad/s / |kappa| lowered the speed"),
              ("centre_backs_up_pct", "%", "share of the path where the centre reference moves backwards (the point's reference "
                                           "turns on the spot at a sharp tip, so the axle must reverse)"),
              ("behind_rms_cm", "cm", "RMS of how far the centre reference is ahead of the robot along its heading"),
              ("behind_max_cm", "cm", "largest such gap (how far pure pursuit falls behind)"),
              ("centre_err_rms_cm", "cm", "RMS distance of the robot centre from the centre reference"),
              ("heading_err_rms_deg", "deg", "RMS heading error against the centre reference")]
dataset("lab8_vs_pp_ideal", "Lab 8 vs pure pursuit on the ideal unicycle (no delay, no motor)",
        "Lab 8 or pure pursuit on one path, simulated with the ROS node's own controller code on a kinematic unicycle",
        ["16_pp_mechanism.py"], cols_ideal, PIP[[c[0] for c in cols_ideal]],
        caveats="Computed for this site (a counterfactual analysis we added after the original experiments). Pure-pursuit-only columns are empty for Lab 8.")
AV = C.read_out("pp_ablation_ideal.csv")
LF = C.read_out("pp_lookahead_floor.csv")
lfm = LF.melt(id_vars=["path"], value_vars=["pp_floor_5cm", "pp_floor_2cm", "pp_floor_0p1cm", "lab8"], var_name="v", value_name="rms_cm")
lfm["variant"] = lfm.v.map({"pp_floor_5cm": "PP, lookahead floor 5 cm (as built)", "pp_floor_2cm": "PP, lookahead floor 2.05 cm",
                            "pp_floor_0p1cm": "PP, lookahead floor 0.1 cm", "lab8": "Lab 8 (as built)"})
lfm["max_cm"] = np.nan
VAR = pd.concat([AV.assign(study="ablation"), lfm[["path", "variant", "rms_cm", "max_cm"]].assign(study="lookahead floor")],
                ignore_index=True)[["study", "path", "variant", "rms_cm", "max_cm"]]
dataset("lab8_vs_pp_variants", "What-if variants of Lab 8 and pure pursuit (ideal unicycle)",
        "one variant of one controller on one path (or the mean over the 50 tuning paths)", ["16_pp_mechanism.py"],
        [("study", "", "ablation (remove the wheel cap, add a 1-step delay, raise the gain, tuned gains) or lookahead floor"),
         ("path", "", "path, or '50 tuning paths (mean)'"), ("variant", "", "what was changed"),
         ("rms_cm", "cm", "RMS tracking error"), ("max_cm", "cm", "largest error (ablation study only)")],
        VAR, caveats="Computed for this site; counterfactuals on the ideal unicycle. Tuned PP: tau 0.317 s, kv 12.7 /s, "
                     "floor 2.05 cm (results/tuned_classical.json).")
FA = C.read_out("pp_families.csv")
FA = FA[["family", "group", "paths", "lab8", "pp", "pp_over_lab8", "pp_worse_paths", "pp_floor_2cm", "pp_v_cap_pct",
         "pp_w_cap_pct", "centre_backs_up_pct"]].rename(columns={"lab8": "lab8_rms_cm", "pp": "pp_rms_cm",
                                                                 "pp_floor_2cm": "pp_floor_2cm_rms_cm"})
dataset("lab8_vs_pp_families", "Lab 8 vs pure pursuit by kind of path (50 random paths)",
        "one family of random paths from tune_rl.py's 50-path tuning set (5 paths each), or a group of families",
        ["16_pp_mechanism.py"],
        [("family", "", "path family of our path generator (sim/tb3sim/dataset.py), or a group mean"),
         ("group", "", "smooth families or families with corners (dataset.GROUPS)"), ("paths", "paths", "paths"),
         ("lab8_rms_cm", "cm", "Lab 8 mean RMS"), ("pp_rms_cm", "cm", "pure pursuit mean RMS"),
         ("pp_over_lab8", "x", "pure pursuit / Lab 8 (means)"), ("pp_worse_paths", "paths", "paths where pure pursuit is worse"),
         ("pp_floor_2cm_rms_cm", "cm", "pure pursuit with a 2.05 cm lookahead floor"),
         ("pp_v_cap_pct", "%", "pure pursuit steps at |v| = 0.22 m/s"), ("pp_w_cap_pct", "%", "steps at |omega| = 2 rad/s"),
         ("centre_backs_up_pct", "%", "share of the path where the centre reference reverses")],
        FA, caveats="Computed for this site on the ideal unicycle. The paths are built in memory exactly as our "
                    "dataset.make_set(5, 8000, t_max=60).")
TR = C.read_out("pp_corner_trace.csv")
dataset("pp_star_tip", "Pure pursuit at the half star's worst tip, step by step (ideal unicycle)",
        "one time step (every 0.25 s from 22 to 31 s) of Lab 8 and pure pursuit on the half star", ["16_pp_mechanism.py"],
        [("t_s", "s", "time since the start of the path"), ("ref_point_speed", "m/s", "speed of the tracked point's reference"),
         ("centre_ref_speed", "m/s", "signed speed of the centre reference (negative = the axle must back up)"),
         ("pp_v", "m/s", "pure pursuit speed command"), ("pp_w", "rad/s", "pure pursuit turn command"),
         ("pp_speed_regulated", "", "1 if the curvature rule lowered pure pursuit's speed"),
         ("pp_centre_behind_cm", "cm", "how far the centre reference is ahead of the robot (pure pursuit is behind)"),
         ("pp_lookahead_cm", "cm", "distance to the carrot"), ("pp_err_cm", "cm", "pure pursuit tracking error"),
         ("lab8_v", "m/s", "Lab 8 speed command"), ("lab8_w", "rad/s", "Lab 8 turn command"), ("lab8_err_cm", "cm", "Lab 8 tracking error")],
        TR, caveats="Computed for this site (ideal unicycle, node code).")
ED = C.read_out("err_dynamics.csv")
ED = ED.rename(columns={"ckey": "controller_key", "ratio_at_0.5s": "ratio_at_0p5s", "ratio_at_1s": "ratio_at_1s",
                        "ratio_at_2s": "ratio_at_2s", "ratio_at_3s": "ratio_at_3s"})
dataset("error_decay", "How fast each controller removes an error (ideal unicycle)",
        "one starting error for one controller, on a straight path at 0.15 m/s", ["16_pp_mechanism.py"],
        [("case", "", "starting error"), ("controller_key", "", "lab8 or pp"), ("e0_cm", "cm", "starting error of the tracked point"),
         ("peak_cm", "cm", "largest error during the run"), ("ratio_at_0p5s", "", "error after 0.5 s / starting error (Lab 8 "
                                                                                 "theory: e<sup>−0.5</sup> = 0.61)"),
         ("ratio_at_1s", "", "after 1 s (theory e<sup>−1</sup> = 0.37)"), ("ratio_at_2s", "", "after 2 s"), ("ratio_at_3s", "", "after 3 s"),
         ("t_to_10pct_s", "s", "time until the error is below 10% of the start")],
        ED, caveats="Computed for this site. The heading case starts with the point on the path, so only the peak is meaningful.")

# ================================================================== uneven_vs_flat.csv, imu.csv
UC = C.read_out("uneven_cells.csv").rename(columns={"ckey": "controller_key", "flat_goal": "flat_goals", "uneven_goal": "uneven_goals"})
dataset("uneven_vs_flat", "Uneven floor vs flat floor (real robot)",
        "one controller version on one slow path that it drove on both floors", ["18_terrain.py"],
        [("controller_key", "", "controller version"), ("label", "", "short name"), ("path", "", "sine_slow, spiral_slow or star_slow"),
         ("n_flat", "runs", "flat-floor runs"), ("n_uneven", "runs", "uneven-floor runs"),
         ("flat_median_cm", "cm", "median RMS, flat"), ("flat_min_cm", "cm", "best, flat"), ("flat_max_cm", "cm", "worst, flat"),
         ("uneven_median_cm", "cm", "median RMS, uneven"), ("uneven_min_cm", "cm", "best, uneven"), ("uneven_max_cm", "cm", "worst, uneven"),
         ("flat_goals", "runs", "goals, flat"), ("uneven_goals", "runs", "goals, uneven"),
         ("uneven_over_flat", "x", "uneven median / flat median")],
        UC, caveats="1–3 runs per cell, different sessions, odometry-measured (wheel slip on the uneven floor is invisible). "
                    "The flat-floor controllers ran unchanged; none used the IMU. What the uneven floor was is not documented.")
IM = C.read_out("imu_runs.csv").rename(columns={"ckey": "controller_key"})
dataset("imu", "What the IMU recorded on each floor", "one real run with IMU logging (slow paths, flat and uneven floor)",
        ["18_terrain.py"],
        [("floor", "", "flat or uneven"), ("run_id", "", "run"), ("controller_key", "", "controller version"),
         ("label", "", "short name"), ("path", "", "path"),
         ("pitch_change_deg", "deg", "largest |pitch - its median over the first second|"),
         ("roll_change_deg", "deg", "largest |roll - its median over the first second|"),
         ("max_abs_pitch_deg", "deg", "largest |pitch| logged"), ("max_abs_roll_deg", "deg", "largest |roll| logged"),
         ("min_tip_margin_mm", "mm", "smallest tip-over margin the node computed from gravity (track.py; warns below 5 mm)"),
         ("imu_rows_dropped", "rows", "rows logged before the first IMU message (left out)")],
        IM, caveats="The IMU was only logged, never used for control in any run.")

# ================================================================== policy_replay.csv
PR = C.read_out("policy_replay.csv")
PRD = pd.DataFrame({"run_id": PR.run_id, "folder": "runs/" + PR.folder, "controller": PR.controller, "controller_key": PR.ckey,
                    "label": PR.ckey.map(label), "policy_logged": PR.policy_logged, "best_file": PR.best, "best_blob": PR.best_blob,
                    "best_max_diff": PR.best_max, "best_rms_diff": PR.best_rms, "best_steps_off_pct": PR.best_pct_off,
                    "runner_up": PR.second.fillna(""), "runner_up_steps_off_pct": PR.second_pct_off, "steps": PR.n_steps})
dataset("policy_replay", "Which policy file each RL run used (offline replay)", "one logged RL run (101 real, 12 Gazebo)",
        ["14_policy_replay.py"],
        [("run_id", "", "run"), ("folder", "", "log folder"), ("controller", "", "logged controller name"),
         ("controller_key", "", "version from the run's name and time (style.controller_meta + the retrain cut-off)"),
         ("label", "", "short name"), ("policy_logged", "", "policy file name the node logged"),
         ("best_file", "", "the historical policy file whose replay reproduces the logged commands best"),
         ("best_blob", "", "its git blob id (7 characters)"),
         ("best_max_diff", "m/s or rad/s", "largest |logged - replayed| command over the run"),
         ("best_rms_diff", "m/s or rad/s", "RMS over steps of the larger of the two differences"),
         ("best_steps_off_pct", "%", "steps where the best file is off by more than 5e-3"),
         ("runner_up", "", "the next-best file"), ("runner_up_steps_off_pct", "%", "steps where the runner-up is off by more than 5e-3"),
         ("steps", "steps", "logged steps")],
        PRD, caveats="For every run best_file equals controller_key (asserted), so the version labels are measured, not guessed.")

# ================================================================== compute_cost.csv
CC = C.read_out("compute_cost.csv")
dataset("compute_cost", "How long one control step takes (indicative)", "one piece of the ROS node's per-tick computation",
        ["19_compute_cost.py"],
        [("component", "", "what was timed (the node's own NumPy functions)"),
         ("us_per_call", "microseconds", "median time per call (7 repeats of 2,000 calls)"),
         ("share_of_50ms_pct", "%", "that time as a share of the 50 ms control period"),
         ("machine", "", "CPU of the machine that ran the timing (not the lab PC that drove the robot)"),
         ("python", "", "Python version"), ("numpy", "", "NumPy version")],
        CC, caveats="Machine-dependent; it shows the order of magnitude only.")

# ================================================================== reproduction.csv (our result tables vs the re-run)
def md_tables(path):
    """[(heading, header cells, [(line number, cells)])] of every markdown table in a repo file"""
    out, heading, cur = [], "", None
    for i, ln in enumerate((C.ROOT / path).read_text().splitlines(), 1):
        st = ln.strip()
        if st.startswith("#"):
            heading = st.lstrip("#").strip()
        if st.startswith("**") and st.endswith("**"):
            heading = heading.split(" | ")[0] + " | " + st.strip("*")
        if st.startswith("|"):
            cells = [c.strip().replace("**", "") for c in st.strip("|").split("|")]
            if cur is None:
                cur = (heading, cells, [])
            elif not all(set(c) <= set(":-") for c in cells if c):
                cur[2].append((i, cells))
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return out


REPRO = []


def check(path, line, row, col, team, mine, unit="cm"):
    t = str(team).replace("%", "").strip()
    if not t or mine is None or (isinstance(mine, float) and np.isnan(mine)):
        return
    nd = len(t.split(".")[1]) if "." in t else 0
    REPRO.append(dict(team_file=f"{path}:{line}", table_row=row, table_column=col, unit=unit, team_value=float(t),
                      rerun_value=float(mine), rerun_rounded=round(float(mine), nd),
                      matches=bool(abs(round(float(mine), nd) - float(t)) < 1e-9), abs_diff=abs(float(mine) - float(t))))


# Gen B: results/classical_vs_rl.md
GBK = {"lab8": "lab8", "lab8_tuned": "lab8_tuned", "rl_lab8": "rl_lab8_dec9", "rl_lab8_op": "rl_lab8_op", "rl_lab8_smo": "rl_lab8_smo",
       "pp": "pp", "pp_tuned": "pp_tuned", "rl_pp": "rl_pp_dec9", "rl_pp_op": "rl_pp_op", "rl_pp_smo": "rl_pp_smo"}
for heading, head, rows_ in md_tables("results/classical_vs_rl.md"):
    for line, cells in rows_:
        ck = GBK.get(cells[0])
        if ck is None:
            continue
        if heading.startswith("50 held-out"):
            q = GB[(GB.path_set == "50 held-out paths") & (GB.ckey == ck)]
            for sim, v in zip(("MuJoCo", "delay 50 ms", "real-like"), cells[1:4]):
                check("results/classical_vs_rl.md", line, cells[0], f"{sim} RMS (50 held-out)", v, q[q.sim == sim].rms_cm.mean())
            check("results/classical_vs_rl.md", line, cells[0], "delay 50 ms jitter", cells[4],
                  q[q.sim == "delay 50 ms"].jitter.mean(), "rad/s per step")
            check("results/classical_vs_rl.md", line, cells[0], "real-like saturated %", cells[5],
                  q[q.sim == "real-like"].sat_pct.mean(), "%")
        else:
            ps = "5 shared paths (half star)" if heading.startswith("shared") else "4 slow paths"
            sim = "MuJoCo" if heading.endswith("MuJoCo") else "real-like"
            q = GB[(GB.path_set == ps) & (GB.sim == sim) & (GB.ckey == ck)].set_index("path").rms_cm
            for colname, v in zip(head[1:], cells[1:]):
                mine = q.mean() if colname == "mean" else q.get(colname, np.nan)
                check("results/classical_vs_rl.md", line, cells[0], f"{sim} {colname}", v, mine)
# Gen A: results/controllers_compare.md
GAK = {"Lab 8 (k=1)": "lab8", "Lab 8 (k=8, tuned)": "lab8_k8", "pure pursuit (tau=0.4, kv=4)": "pp",
       "pure pursuit (tau=0.4, kv=8, tuned)": "pp_best", "pure RL": "rl_pure", "RL residual on Lab 8": "rl_lab8_v1",
       "RL residual on pure pursuit": "rl_pp_v1"}
for heading, head, rows_ in md_tables("results/controllers_compare.md"):
    for line, cells in rows_:
        ck = GAK.get(cells[0])
        if ck is None:
            continue
        if heading.startswith("MuJoCo"):
            q = GA[(GA.sim == "MuJoCo") & (GA.ckey == ck)].set_index("path")
            for colname, v in zip(head[1:], cells[1:]):
                if colname in ("eight", "sine", "spiral", "star"):
                    check("results/controllers_compare.md", line, cells[0], f"MuJoCo {colname}", v,
                          q.rms_cm.get("star_full" if colname == "star" else colname))
                elif colname == "average":
                    check("results/controllers_compare.md", line, cells[0], "MuJoCo average", v, q.rms_cm.mean())
                elif colname.startswith("max err"):
                    check("results/controllers_compare.md", line, cells[0], "MuJoCo worst max error", v, q.max_cm.max())
                elif colname.startswith("at v/w"):
                    check("results/controllers_compare.md", line, cells[0], "MuJoCo at v/w limit %", v, q.sat_pct.mean(), "%")
        else:
            star = heading.startswith("Star")
            for sim, v in zip(head[1:], cells[1:]):
                q = GA[(GA.sim == sim) & (GA.ckey == ck)]
                mine = q[q.path == "star_full"].rms_cm.mean() if star else q.rms_cm.mean()
                check("results/controllers_compare.md", line, cells[0], f"{sim} {'star' if star else 'average'}", v, mine)
# v1 residual check: results/residual_check.md (100 random paths)
for heading, head, rows_ in md_tables("results/residual_check.md"):
    if "100 new random paths" not in heading or head[0] != "kind of path":
        continue
    base, res = ("lab8", "rl_lab8_v1") if "Lab 8" in head[1] else ("pp", "rl_pp_v1")
    for line, cells in rows_:
        fam = None if cells[0] == "all 100" else cells[0]
        q = GR if fam is None else GR[GR.family == fam]
        b_, r_ = q[q.ckey == base].set_index("path").rms_cm, q[q.ckey == res].set_index("path").rms_cm
        check("results/residual_check.md", line, cells[0], head[1], cells[1], b_.mean())
        check("results/residual_check.md", line, cells[0], head[2], cells[2], r_.mean())
        check("results/residual_check.md", line, cells[0], "wins %", cells[4], float((r_ < b_.loc[r_.index]).mean() * 100), "%")
# Gazebo: results/controllers_gazebo.md vs the 20 logged runs
GZK = {"Lab 8 (k=1)": "lab8", "pure pursuit (tau=0.4, kv=4)": "pp", "RL + Lab 8": "rl_lab8_v1", "RL + pure pursuit": "rl_pp_v1",
       "pure RL": "rl_pure"}
gzl = R[R.env == "gazebo"]
for heading, head, rows_ in md_tables("results/controllers_gazebo.md"):
    for line, cells in rows_:
        ck = GZK.get(cells[0])
        if ck is None:
            continue
        q = gzl[gzl.ckey == ck].set_index("path")
        for colname, v in zip(head[1:], cells[1:]):
            if colname in ("eight", "sine", "spiral", "star"):
                check("results/controllers_gazebo.md", line, cells[0], f"Gazebo {colname}", v,
                      q.rms_cm.get("star_full" if colname == "star" else colname))
            elif colname == "average":
                check("results/controllers_gazebo.md", line, cells[0], "Gazebo average", v, q.rms_cm.mean())
            elif colname.startswith("at v/w"):
                check("results/controllers_gazebo.md", line, cells[0], "Gazebo at v/w limit % (worst run)", v,
                      q.saturated_pct.max(), "%")
RP_ = pd.DataFrame(REPRO)
dataset("reproduction", "Our simulation tables, re-run",
        "one number in one of our result tables, next to the same number from this site's re-run",
        ["17_sim_benchmarks.py", "01_run_metrics.py", "data.py"],
        [("team_file", "", "our results file and line"), ("table_row", "", "the row (controller or path kind)"),
         ("table_column", "", "what the column measures"), ("unit", "", "unit of the value"),
         ("team_value", "", "the value printed in our file"), ("rerun_value", "", "the value from the re-run"),
         ("rerun_rounded", "", "the re-run rounded to the precision we originally reported"),
         ("matches", "", "True if the rounded re-run equals the printed value"),
         ("abs_diff", "", "absolute difference between the unrounded re-run and the printed value")],
        RP_, caveats="The Gazebo rows compare our table with the 20 logged Gazebo runs (no re-simulation).")
print(f"reproduction: {int(RP_.matches.sum())} of {len(RP_)} cells match our printed values; largest difference "
      f"{RP_.abs_diff.max():.3f}")

# ================================================================== facts.csv
facts = []


def fact(topic, key, value, unit, definition, script):
    facts.append(dict(topic=topic, key=key, value=value, unit=unit, definition=definition, script=script))


for r in C.read_out("headline.csv").itertuples():
    fact("runs", r.key, r.value, r.unit, r.definition, "15_inventory.py")
for r in C.read_out("odom_timing_stats.csv").itertuples():
    fact("odometry and timing", r.statistic, r.value, "", r.note if isinstance(r.note, str) else "", "13_odom_timing_stats.py")
for r in C.read_out("jitter_effects_corr.csv").itertuples():
    sub = r.subset if isinstance(r.subset, str) else "all"
    fact("jitter", f"spearman {r.x} vs {r.y} ({sub})", r.spearman, "", f"Spearman correlation over {r.n} real slow-path runs "
         f"(floor-uncertain left out), p = {r.p:.2g}", "10_jitter_effects.py")
for r in C.read_out("pp_corner_summary.csv").itertuples():
    fact("lab8 vs pp", r.statistic, r.value, "", r.note if isinstance(r.note, str) else "", "16_pp_mechanism.py")
for r in C.read_out("uneven_summary.csv").itertuples():
    fact("terrain", r.statistic, r.value, "", "", "18_terrain.py")
for r in C.read_out("imu_summary.csv").itertuples():
    for col in ("runs", "pitch_change_median_deg", "pitch_change_max_deg", "roll_change_median_deg", "roll_change_max_deg",
                "tip_margin_median_mm", "tip_margin_lowest_mm"):
        fact("terrain", f"imu {r.floor} {col}", getattr(r, col), "", "IMU statistics per floor (imu.csv)", "18_terrain.py")
for f_, g_ in RP_.groupby(RP_.team_file.str.split(":").str[0]):
    fact("reproduction", f"{f_}: cells compared", len(g_), "cells", "numbers in our table compared with the re-run", "data.py")
    fact("reproduction", f"{f_}: cells that match", int(g_.matches.sum()), "cells", "rounded re-run equals the printed value", "data.py")
    nm = g_[~g_.matches]
    fact("reproduction", f"{f_}: largest difference where it does not match", float(nm.abs_diff.max()) if len(nm) else 0.0,
         "cm" if (nm.unit == "cm").all() else "", "largest |re-run - printed value| among the cells whose rounded re-run differs",
         "data.py")
SW = C.read_out("bench_gen_a_sweeps.csv")
for r in SW.itertuples():
    fact("simulation", f"gen A sweep {r.sweep} {r.setting}", r.mean_rms_cm, "cm", "mean RMS over the 4 shared paths (full star), "
         "MuJoCo", "17_sim_benchmarks.py")
FT = pd.DataFrame(facts)
dataset("facts", "Single numbers that are not in a table", "one statistic", ["13_odom_timing_stats.py", "15_inventory.py",
                                                                             "16_pp_mechanism.py", "18_terrain.py", "10_jitter_effects.py",
                                                                             "17_sim_benchmarks.py"],
        [("topic", "", "topic"), ("key", "", "what the number is"), ("value", "", "the number"), ("unit", "", "its unit"),
         ("definition", "", "definition or note"), ("script", "", "script that computed it")],
        FT, caveats="See the topic's other CSVs for the per-run data behind each number.")

# ================================================================== write CSVs
for d in DATASETS:
    d["frame"].to_csv(C.DOCS_DATA / f"{d['name']}.csv", index=False, float_format="%.6g")
names = {d["name"] for d in DATASETS}
for p in C.DOCS_DATA.glob("*.csv"):          # remove CSVs this script no longer writes
    if p.stem not in names:
        p.unlink()
print(f"wrote {len(DATASETS)} CSVs to {C.DOCS_DATA}")

# ================================================================== the data page
ORDER_PAGE = ["runs", "sessions", "repeatability", "real_slow_flat", "nominal_ladder", "sim_to_real_by_path", "sim_rank",
              "sim_rollouts", "plant_id", "ablation", "jitter", "jitter_groups", "jitter_gazebo_vs_real", "lab8_vs_pp",
              "lab8_vs_pp_ideal", "lab8_vs_pp_variants", "lab8_vs_pp_families", "pp_star_tip", "error_decay", "sim_benchmark",
              "uneven_vs_flat", "imu", "policy_replay", "reproduction", "compute_cost", "facts"]
assert sorted(ORDER_PAGE) == sorted(names), set(names) ^ set(ORDER_PAGE)
GROUPS = [("Runs", ["runs", "sessions", "repeatability"]),
          ("Results and the sim-to-real gap", ["real_slow_flat", "nominal_ladder", "sim_to_real_by_path", "sim_rank", "sim_rollouts",
                                               "plant_id", "ablation"]),
          ("Jitter", ["jitter", "jitter_groups", "jitter_gazebo_vs_real"]),
          ("Lab 8 vs pure pursuit", ["lab8_vs_pp", "lab8_vs_pp_ideal", "lab8_vs_pp_variants", "lab8_vs_pp_families", "pp_star_tip",
                                     "error_decay"]),
          ("Simulation benchmarks", ["sim_benchmark"]),
          ("Uneven floor", ["uneven_vs_flat", "imu"]),
          ("Checks and other numbers", ["policy_replay", "reproduction", "compute_cost", "facts"])]
by = {d["name"]: d for d in DATASETS}
e = html.escape


def code_link(script):
    return f'<a href="{CODE % script}">{e(script)}</a>'


P = ["<!-- title: Data -->",
     f"<!-- description: The {len(DATASETS)} CSV files behind the results of the TurtleBot3 tracking project, computed for this "
     "website from our run logs, policy files and simulators, with every column defined. -->",
     "<!-- generated by website/analysis/data.py from the same schema that writes the CSVs; edit data.py, not this file -->",
     '<section class="band data-page"><div class="wrap">',
     '<p class="kicker"><a href="{{root}}index.html">Project home</a></p>',
     "<h1>Data</h1>",
     '<p class="lede">Every measured or re-simulated number in our results tables comes from one of the CSV files below. '
     "We generated these files from our run logs, policy files and simulators using the scripts in "
     '<a href="{{root}}code/index.html">website/analysis</a>, which only read the repository. Each file has one header row; '
     "units are in the column names or listed below.</p>",
     '<div class="note"><p><b>Read these numbers with three caveats.</b></p><ul>'
     "<li><b>Odometry, not ground truth.</b> Real-robot errors are what the robot's own wheel odometry measured. "
     "Wheel slip and drift do not show. No run used the AR-tag pose.</li>"
     "<li><b>Small samples.</b> Most controller-and-path combinations were run once or twice on the robot. Repeat runs of "
     "the same configuration differ by a median factor of "
     + "{:.1f}".format(float(FT.set_index("key").loc["repeat_median_ratio", "value"])) +
     " (worst / best), so smaller differences cannot be ranked.</li>"
     "<li><b>One floor rule.</b> Three Lab 8 sine_slow runs were filed as flat-floor runs but "
     "committed together with an uneven-floor session that was later deleted. Their floor is uncertain, so they are left "
     "out of every flat-floor and uneven-floor statistic (floor = flat-uncertain in runs.csv).</li></ul>"
     "<p>Simulated numbers come from our simulators re-run for this site with the exact policy file each run used "
     "(taken from git history). Where we published the same benchmark, the re-run matches "
     f"{int(RP_.matches.sum())} of its {len(RP_)} numbers to the printed digits; the other {int((~RP_.matches).sum())} differ by "
     f"at most {RP_[~RP_.matches].abs_diff.max():.3f} cm (reproduction.csv).</p></div>",
     '<h2 class="sub" id="data-files">Files</h2>']
for gname, items in GROUPS:
    P.append(f"<p><b>{e(gname)}:</b> " + ", ".join(
        f'<a href="#csv-{n}">{n}.csv</a>' for n in items) + "</p>")
for gname, items in GROUPS:
    P.append(f'<h2 class="sub" id="data-{gname.lower().split()[0]}">{e(gname)}</h2>')
    for n in items:
        d = by[n]
        f = d["frame"]
        size = (C.DOCS_DATA / f"{n}.csv").stat().st_size
        P.append(f'<h3 id="csv-{n}">{n}.csv <span class="muted">· {e(d["title"])}</span></h3>')
        P.append(f'<p><a href="{{{{root}}}}data/{n}.csv" download>Download {n}.csv</a> ({len(f)} rows, '
                 f"{len(f.columns)} columns, {size / 1024:.0f} KB). <b>One row:</b> {e(d['row'])}. <b>Made by:</b> "
                 + ", ".join(code_link(s) for s in d["scripts"]) + ".</p>")
        if d["about"]:
            P.append(f"<p>{e(d['about'])}</p>")
        sym = lambda t: t.replace("+-", "±").replace("-+", "∓").replace(">=", "≥").replace("<=", "≤")  # noqa: E731
        rows_html = "".join(f'<tr><td class="l"><code>{e(c)}</code></td><td class="l">{e(u) if u else "–"}</td>'
                            f'<td class="l wrap-cell">{sym(dfn)}</td></tr>' for c, u, dfn in d["columns"])
        P.append(f'<details class="more"{" open" if n in ("runs", "real_slow_flat") else ""}><summary>Columns of {n}.csv '
                 f"({len(d['columns'])})</summary>"
                 f'<div class="table-wrap"><table class="stack"><caption><b>{n}.csv columns.</b> Name, unit and definition.</caption>'
                 '<thead><tr><th scope="col" class="l">Column</th><th scope="col" class="l">Unit</th>'
                 '<th scope="col" class="l">Definition</th></tr></thead>'
                 f"<tbody>{rows_html}</tbody></table></div></details>")
        if d["caveats"]:
            P.append(f'<p class="muted"><b>Caveats:</b> {e(d["caveats"]).replace("&gt;=", "≥").replace("&lt;=", "≤")}</p>')
P.append("</div></section>")
page = "\n".join(P) + "\n"
(C.HERE.parent / "pages").mkdir(exist_ok=True)
(C.HERE.parent / "pages" / "data.html").write_text(page)
schema = {d["name"]: dict(title=d["title"], row=d["row"], scripts=d["scripts"],
                          columns=[dict(name=c, unit=u, definition=html.unescape(x)) for c, u, x in d["columns"]])
          for d in DATASETS}
(C.CACHE / "schema.json").write_text(json.dumps(schema, indent=1))
print(f"wrote website/pages/data.html ({len(page) // 1024} KB)")
