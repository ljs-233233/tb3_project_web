"""Shared bits for the deep-dive figures (deep_*.py): controller order, labels and data paths.

The deep dives answer the course staff's feedback (sim-to-real gap, jitter, Lab 8 vs pure pursuit).
Every number is read from docs/data/*.csv (made by website/analysis/) or from the team's run logs.
"""
from pathlib import Path

import pandas as pd

import webstyle as W

ROOT = W.ROOT
DATA = ROOT / "docs" / "data"
RUNS = ROOT / "runs"

# controller_key -> logged controller name (for the team's style.controller_meta: colour + marker)
LOG_NAME = {"lab8": "lab8", "lab8_tuned": "lab8_tuned", "pp": "pp", "pp_tuned": "pp_tuned",
            "rl_lab8_dec9": "rl_lab8", "rl_lab8_op": "rl_lab8_op", "rl_lab8_smo": "rl_lab8_smo",
            "rl_pp_dec9": "rl_pp", "rl_pp_op": "rl_pp_op", "rl_pp_smo": "rl_pp_smo",
            "rl_lab8_v1": "rl_lab8", "rl_pp_v1": "rl_pp"}
# names used on the site: the repository's own controller names (README.md, policies/)
SHORT = {"lab8": "lab8", "lab8_tuned": "lab8_tuned", "pp": "pp", "pp_tuned": "pp_tuned",
         "rl_lab8_dec9": "rl_lab8", "rl_lab8_op": "rl_lab8_op", "rl_lab8_smo": "rl_lab8_smo",
         "rl_pp_dec9": "rl_pp", "rl_pp_op": "rl_pp_op", "rl_pp_smo": "rl_pp_smo",
         "rl_lab8_v1": "rl_lab8 (first version)", "rl_pp_v1": "rl_pp (first version)"}
# rows of the per-controller dot plots: the 10 versions with 3+ slow-path runs on the flat floor,
# split by whether their turn command chatters on the robot (docs/data/jitter.csv, column chatters)
SMOOTH = ["lab8", "pp", "rl_lab8_smo", "rl_pp_smo"]
CHATTER = ["lab8_tuned", "pp_tuned", "rl_lab8_dec9", "rl_lab8_op", "rl_pp_dec9", "rl_pp_op"]


def meta(key):
    """colour / marker of a controller version, from the team's deck style."""
    from datetime import datetime
    when = datetime(2026, 12, 9, 13, 0) if key.endswith("dec9") else datetime(2026, 11, 24, 12, 0)
    return W.controller_meta(LOG_NAME[key], when)


def csv(name):
    return pd.read_csv(DATA / f"{name}.csv")


def check_groups(jit):
    """The smooth / chattering split must match the chatters flag in docs/data/jitter.csv (flat floor)."""
    flat = jit[jit.floor == "flat"].set_index("controller_key")
    for k in SMOOTH:
        assert not bool(flat.loc[k, "chatters"]), k
    for k in CHATTER:
        assert bool(flat.loc[k, "chatters"]), k


def run_log(folder, run_id):
    """A real-robot run log with the tracked-point error (odometry-measured), via the team's loader."""
    return W.load_run(RUNS / folder / f"{run_id}.csv")


def fmt_cm(x):
    """site number style: 2 decimals below 10 cm, 1 decimal at 10 cm and above."""
    return f"{x:.1f}" if x >= 10 else f"{x:.2f}"


__all__ = ["W", "ROOT", "DATA", "RUNS", "SHORT", "SMOOTH", "CHATTER", "meta", "csv", "check_groups", "run_log",
           "fmt_cm", "Path"]
