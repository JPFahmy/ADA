#!/usr/bin/env bash
# Run every notebook in order, each in a fresh kernel, and print the running times.
# Code written with the help of Claude Code. Analysis choices and review by the author.
# Usage, from the repository root: bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")/code"
start=$SECONDS
for nb in 01_get_data 02_clean 03_model 03b_play_measures 03c_profiles 03d_robustness 04_figures; do
    t=$SECONDS
    echo "Running $nb.ipynb ..."
    python -m jupyter nbconvert --to notebook --execute --inplace "$nb.ipynb" --log-level=WARN
    echo "  done in $((SECONDS - t)) s"
done
echo "All notebooks done in $((SECONDS - start)) s."
