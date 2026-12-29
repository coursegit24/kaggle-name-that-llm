#!/usr/bin/env bash
# Reproduce the leak-free CV ledger and a local submission file.
# Expects the competition files (train.csv, test.csv, sample_submission.parquet) in ./data.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
mkdir -p results
"$PY" src/cv_experiments.py   # Stages 0-2 (writes results/cv_folds.npy and ckpt_s0..s2.npz), then stops before its slower Stage 3
"$PY" src/stage3_ensemble.py  # Stage 3 multi-family ensemble on the same folds, reusing the Stage 0-2 checkpoints
"$PY" src/finalize_ledger.py  # nested calibration study and final deployment rule -> results/experiment_ledger.json
"$PY" -m jupyter nbconvert --to notebook --execute --inplace notebooks/name_that_llm_submission.ipynb
