# Analysis for the website

These scripts were written for the project website, not by the team for the project. They compute
every number, table and data file the website quotes from the team's own material: the run logs in
`runs/`, the reference paths in `trajectories/`, the policy files (taken from git history), the
ROS 2 node's controller code, the team's simulators in `sim/`, and the team's result and
presentation files. They only **read** the repository. They write to:

| where | what |
|---|---|
| `website/analysis/.cache/` (git-ignored) | policy files extracted from git, intermediate results (`out/`), a run log |
| `docs/data/*.csv` | the published data files (one header row each), made by `data.py` |
| `website/pages/data.html` | the data page that documents every CSV (rendered to `docs/data/index.html` by `website/build.py`) |
| `website/partials/tables/*.html` | the HTML tables the website includes, made by `tables.py` |
| `website/data/numbers.json`, `numbers.md` | the canonical numbers for the website's text, made by `canonical_numbers.py` |

## Run

```bash
cd tb3_project_clone
.venv-sim/bin/python -B website/analysis/run_all.py               # everything, about 28 min on 4 CPU cores
.venv-sim/bin/python -B website/analysis/run_all.py --reuse-sim   # skip the simulator steps whose results are cached
.venv-sim/bin/python -B website/analysis/run_all.py --from data.py   # only re-publish (seconds)
```

Python: the project's `.venv-sim` (JAX on CPU, MuJoCo/MJX, NumPy, pandas, SciPy). Always use `-B`
(the scripts also switch byte-code caching off themselves) so that importing the team's modules
never writes `__pycache__` folders into the repository. `git` must be on the path (read-only
`git show` / `git rev-parse` for the historical policy files and training logs). The whole pipeline was
run end to end from an empty `.cache/` twice (2026-12-17, 4 CPU cores: 1669 s and 1696 s; no step was
seeded from an earlier result). The two runs agree exactly (the second only writes the intermediate files with
more digits), except the machine-dependent timing in `compute_cost.csv`.

## The steps

S-numbers are the labels the exploratory notes behind the website used for the same computations.

| script | computes | reads | writes (`.cache/out/`) | time |
|---|---|---|---|---|
| `common.py` | paths, run loading and labelling (environment, floor, path, speed, controller version), the metric definitions, the policy files by version (`git show <commit>:policies/<file>`, blob ids checked) | runs/, trajectories/, presentation/figures/style.py | `.cache/policies/` | – |
| `01_run_metrics.py` (S01) | per-run labels and metrics for all 181 logs: RMS (checked against the logged value), max, jitter (the team's definition and a 0.1 s version), turn reversals, spectrum, heading wobble, saturation, wheel demand ≥ 0.19 m/s, odometry stalls, distance; labels checked against `presentation/data/real_runs.csv` | runs/ | `run_metrics.csv` | 5 s |
| `14_policy_replay.py` | replays all 113 RL runs through every historical policy file; asserts that the file named by each run's label reproduces its commands | runs/, policies from git | `policy_replay.csv` | 30 s |
| `15_inventory.py` | headline counts, sessions, repeat runs, failures | `run_metrics.csv` | `headline.csv`, `sessions.csv`, `repeatability.csv`, `failures.csv` | 5 s |
| `02_sim_rollouts.py` (S02) | every controller version on the 10 paths in the team's simulators (ideal unicycle, MuJoCo/MJX, delay 50 ms, real-like with 50/100/150/200 ms delay, a Gazebo-like stand-in), keeping the commands | sim/tb3sim, trajectories/ | `sim_metrics_all.csv`, `sim_cmds_all.npz` | 7 min |
| `07_identified_model.py` (S07) | the same with the plant identified from the robot logs (150 ms delay, 50 ms lag, 94 % speed, 0.19 m/s cap) | as 02 | `sim_metrics_identified.csv`, `sim_cmds_identified.npz` | 20 s |
| `03_plant_id.py` (S03) | fits delay + lag + gain from command to odometry, per run (real, Gazebo, and simulated runs with a known answer) | runs/, `sim_cmds_all.npz` | `plant_id_runs.csv`, `plant_id_summary.csv` | 15 s |
| `04_pp_vs_lab8.py` (S04) | Lab 8 vs pure pursuit error decomposition (along / across / contour, star tips), pure pursuit internals replayed on the logged poses | runs/, sim npz files | `decomp_*.csv`, `pp_internals.csv` | 25 s |
| `05_sensitivity.py` (S05) | re-evaluates every controller on the logged states: replay check, turn-command sensitivity to pose, response to odometry stalls | runs/, policies | `sensitivity_runs.csv` | 40 s |
| `06_residual_usage.py` (S06) | how the residual policies use their correction band (time at the edge, edge flips) | runs/, policies | `residual_usage_runs.csv` | 10 s |
| `08_sim2real.py` (S08) | sim-to-real tables per path and per controller, rank agreement, jitter prediction | 01, 02, 07 outputs | `s2r_*.csv`, `jitter_real_vs_sim.csv`, `jitter_prediction.csv` | 2 s |
| `09_ablation.py` (S09) | the identified model with one effect removed at a time (delay, speed shortfall, wheel cap) | as 02 | `ablation.csv`, `ablation_summary.csv` | 40 s |
| `10_jitter_effects.py` (S10) | smooth vs chattering controllers: errors, misses, wheel demand; correlations | `run_metrics.csv` | `jitter_effects_*.csv` | 2 s |
| `13_odom_timing_stats.py` (S13) | odometry stalls and backward jumps, control-loop period, Gazebo's 2 rows per 0.1 s | runs/, 05 output | `odom_timing_stats.csv`, `odom_backjumps.csv` | 2 s |
| `16_pp_mechanism.py` | why Lab 8 beats pure pursuit, on the ideal unicycle with the node's code: decomposition, the star tip step by step, ablations, lookahead floor, 50 random paths by family, error decay | trajectories/, node code | `pp_*.csv`, `err_dynamics.csv` | 25 s |
| `17_sim_benchmarks.py` | the team's simulation benchmarks re-run: Gen A (Nov 24, results/controllers_compare.md), the v1 residual check (results/residual_check.md), Gen B (Dec 9, results/classical_vs_rl.md) plus v5 and pure RL | sim/, policies | `bench_*.csv` | 18 min |
| `18_terrain.py` | uneven floor vs flat floor per controller and path; IMU statistics | `run_metrics.csv`, runs/ | `uneven_*.csv`, `imu_*.csv` | 5 s |
| `19_compute_cost.py` | time per call of the node's controller code (indicative; this machine, not the lab PC) | node code | `compute_cost.csv` | 10 s |
| `data.py` | builds every `docs/data/*.csv` and `website/pages/data.html` from one schema | `.cache/out/` | docs/data/, pages/data.html | 5 s |
| `tables.py` | the website's HTML tables (`website/partials/tables/*.html`) | docs/data/ | partials/tables/ | 2 s |
| `canonical_numbers.py` | `website/data/numbers.json` and `numbers.md`: canonical numbers, the check of the site plan, numbers not to quote, conflicting definitions | docs/data/, team files | website/data/ | 3 s |
| `fmt.py` | number formatting in the website's style | – | – | – |
| `run_all.py` | runs everything above in order; `--reuse-sim`, `--from`, `--only` | – | `.cache/run_all.log` | – |

## Inputs that are not in the repository's code

- `inputs/gif_runs.csv`: which logged run each of the 110 GIFs in `runs/` shows. The GIF file names
  carry no time stamp (each repeat overwrote the file), so the match was made for this website by
  comparing each GIF's frames (red tracked-point path, and the text box with time and RMS where
  readable) with the logged runs; two independent matchings agreed on all 110. `runs/real/eight_lab8.gif`
  shows the pure-RL run `eight_rl_20261123-172949`.
- Historical policy files: `common.POLICY_SPECS` lists the commit, path and git blob id of each
  version (v1 from 6c32ea0, v2/v3/v4 from 55e8085, Dec 9 from 338e6a2, v5 from 6883d7d / 3a6df86,
  pure RL from 3f2d25d); `14_policy_replay.py` proves the assignment run by run.

## Rules the numbers follow

- **Error** = RMS distance between the tracked point (0.10 m ahead of the wheel axle) and the timed
  reference point over the reference duration. On the robot it is measured by wheel odometry (no
  ground truth; no run used the AR-tag pose).
- **Jitter** = mean |change of the turn-rate command| between consecutive control steps (rad/s per
  step). Real robot: 50 ms steps. Gazebo logged 2 rows per 0.1 s tick, so its per-row jitter is
  compared with the robot only on a common 0.1 s step.
- **Floor rule**: three Lab 8 sine_slow runs of Dec 8 15:35-15:37 were filed as flat-floor runs but
  committed together with an uneven-floor session that was later deleted. They are left out of every
  flat-floor and uneven-floor statistic (`floor = flat-uncertain` in `runs.csv`). The Lab 8 star_slow
  run filed in `runs/real` on Dec 9 20:23 counts as uneven floor (its IMU matches the uneven runs).
- **Policy versions**: `rl_lab8` / `rl_pp` logged before 2026-12-09 12:34 = v1 (Nov 24), after = the
  Dec 9 retrain; `_op` = `_v3`, `_smo` = `_v4` (presentation/figures/style.py `controller_meta`,
  `RETRAIN_CUTOFF`), verified by replay.
- **Sim-to-real ratios** are computed run by run (each run against the same controller version
  simulated on the same path), then the median is taken.

## Checks built into the scripts

- The recomputed RMS equals the node's logged value for all 181 runs (< 1e-3 cm).
- Labels, paths and jitter equal the team's run index `presentation/data/real_runs.csv`.
- For all 113 RL runs, the policy file named by the label reproduces the logged commands (largest
  difference 4.5e-3); the runner-up file is off by more than 5e-3 on at least 14 % of steps.
- The re-evaluated classical and RL commands reproduce the logged ones (≤ 0.011 rad/s; 05).
- The simulators reproduce the team's published tables: `docs/data/reproduction.csv` compares every
  number of results/classical_vs_rl.md, controllers_compare.md, residual_check.md and
  controllers_gazebo.md with the re-run (445 of 455 match to the printed digits; the other 10 differ by
  at most 0.034 cm, rounding-level).
- Ported from the exploratory analyses done while preparing the website; a full run reproduces
  those results exactly (same numbers to the last digit for every shared output).
