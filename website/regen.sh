#!/usr/bin/env bash
# Regenerate everything this site derives from docs/data and the run logs (tables, figures, diagrams,
# the runs page), then build docs/ without the viewer bundle. Python: the project's 3.12 environment
# (needs pandas, scipy, matplotlib; the Inter font for the figures).
#
#     bash website/regen.sh            # all of it, about a minute
#     bash website/regen.sh build      # only the runs page and the build
set -u
cd "$(dirname "$0")"
PY=${PY:-$HOME/tb3_project/.venv-sim/bin/python}
if [ "${1:-all}" = all ]; then
  echo "== tables"; (cd analysis && "$PY" -B tables.py) 2>&1 | tail -4
  for f in intro_diagrams results_slow_runs results_repeatability deep_s2r deep_jitter deep_pp; do
    echo "== $f"; (cd figures && timeout 600 "$PY" -B "$f.py") 2>&1 | tail -3
  done
fi
echo "== runs page"; "$PY" -B runs_page.py 2>&1 | tail -2
echo "== build"; "$PY" build.py --fast 2>&1 | tail -6
