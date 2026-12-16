#!/usr/bin/env bash
# Full rebuild: pull data, run both pipelines, rank, compare. Run from the repo root.
# R packages needed: arrow, dplyr, tidyr, xgboost  (install.packages(c("arrow","dplyr","tidyr","xgboost")))
set -euo pipefail
python3 python/pull_data.py
python3 python/run_models.py
python3 python/rank.py
python3 python/headline_card.py
Rscript r/run_models.R
Rscript r/rank.R
python3 python/compare.py
