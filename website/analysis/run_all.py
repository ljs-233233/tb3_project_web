"""Regenerate everything the website quotes from the team's logs and simulators, in order.

    .venv-sim/bin/python -B website/analysis/run_all.py               # everything (about 28 min on 4 cores)
    .venv-sim/bin/python -B website/analysis/run_all.py --reuse-sim   # keep cached simulator results if present
    .venv-sim/bin/python -B website/analysis/run_all.py --from 08_sim2real.py
    .venv-sim/bin/python -B website/analysis/run_all.py --only tables.py

Each step is a separate script run with `python -B` (no byte-code files). Intermediate results go
to website/analysis/.cache/ (git-ignored); the published outputs are written by the last three
steps: data.py (docs/data/*.csv and website/pages/data.html), tables.py
(website/partials/tables/*.html) and canonical_numbers.py (website/data/numbers.json and numbers.md).
With --reuse-sim the slow simulator steps (02, 07, 09, 17) are skipped when all their outputs
exist in .cache/out/. A log of the run is written to .cache/run_all.log.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / ".cache" / "out"
# (script, outputs that let --reuse-sim skip it; empty = always run)
STEPS = [
    ("01_run_metrics.py", []),
    ("14_policy_replay.py", []),
    ("15_inventory.py", []),
    ("02_sim_rollouts.py", ["sim_metrics_all.csv", "sim_cmds_all.npz"]),
    ("07_identified_model.py", ["sim_metrics_identified.csv", "sim_cmds_identified.npz"]),
    ("03_plant_id.py", []),
    ("04_pp_vs_lab8.py", []),
    ("05_sensitivity.py", []),
    ("06_residual_usage.py", []),
    ("08_sim2real.py", []),
    ("09_ablation.py", ["ablation.csv", "ablation_summary.csv"]),
    ("10_jitter_effects.py", []),
    ("13_odom_timing_stats.py", []),
    ("16_pp_mechanism.py", []),
    ("17_sim_benchmarks.py", ["bench_gen_a.csv", "bench_gen_a_sweeps.csv", "bench_residual.csv", "bench_gen_b.csv"]),
    ("18_terrain.py", []),
    ("19_compute_cost.py", []),
    ("data.py", []),
    ("tables.py", []),
    ("canonical_numbers.py", []),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reuse-sim", action="store_true", help="skip simulator steps whose outputs are cached")
    ap.add_argument("--from", dest="start", help="start at this step (file name)")
    ap.add_argument("--only", help="run only this step (file name)")
    a = ap.parse_args()
    names = [s for s, _ in STEPS]
    steps = STEPS
    if a.only:
        steps = [s for s in STEPS if s[0] == a.only]
        assert steps, f"unknown step {a.only}; steps: {names}"
    elif a.start:
        assert a.start in names, f"unknown step {a.start}; steps: {names}"
        steps = STEPS[names.index(a.start):]
    (HERE / ".cache").mkdir(exist_ok=True)
    log = open(HERE / ".cache" / "run_all.log", "a")
    log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} run_all {' '.join(sys.argv[1:])}\n")
    t_all = time.time()
    for script, outputs in steps:
        if a.reuse_sim and outputs and all((OUT / o).exists() for o in outputs):
            print(f"--- {script}: reusing cached {', '.join(outputs)}", flush=True)
            log.write(f"{script}: reused cache\n")
            continue
        print(f"--- {script}", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-B", str(HERE / script)], cwd=HERE)
        dt = time.time() - t0
        log.write(f"{script}: exit {r.returncode}, {dt:.0f} s\n")
        log.flush()
        if r.returncode != 0:
            sys.exit(f"{script} failed (exit {r.returncode})")
        print(f"--- {script} done in {dt:.0f} s", flush=True)
    log.write(f"all done in {time.time() - t_all:.0f} s\n")
    print(f"all done in {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
