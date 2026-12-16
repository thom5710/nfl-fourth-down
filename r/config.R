# Settings shared by every step of the R pipeline.
# Same numbers as python/config.py so the two versions can be compared play by play.

# Run every script from the repo root, e.g. Rscript r/run_models.R
ROOT <- getwd()
RAW_DIR <- file.path(ROOT, "data", "raw")
OUT_DIR <- file.path(ROOT, "outputs")
TABLE_DIR <- file.path(OUT_DIR, "tables")
INTER_DIR <- file.path(OUT_DIR, "intermediate")

PBP_URL <- "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_%d.parquet"

TRAIN_SEASONS <- 2014:2025   # 2026 is held out of every model
EVAL_SEASONS <- 2018:2026
RANK_SEASON <- 2026

CLEAR_EDGE <- 0.02           # a "clear" call: best option wins by 2+ points of WP
MIN_WP <- 0.05               # only judge decisions while the game is in doubt
MAX_WP <- 0.95

SECONDS_GO <- 6; SECONDS_PUNT <- 8; SECONDS_FG <- 6
MAX_FG_DISTANCE <- 65

BASE_FEATURES <- c("score_diff", "game_seconds_remaining", "half_seconds_remaining",
                   "yardline_100", "down", "ydstogo", "pos_timeouts", "def_timeouts",
                   "receive_2h_ko", "pos_spread", "is_home")
WP_FEATURES <- c(BASE_FEATURES, "diff_time_ratio", "spread_time")
# More points and a bigger spread can never lower win probability.
WP_MONOTONE <- c(1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1)

# xgboost settings chosen to mirror the LightGBM ones in Python
# (31 leaves, 0.03 learning rate, 1000 rounds, 80% row and column sampling).
WP_PARAMS <- list(
  objective = "binary:logistic", eval_metric = "logloss",
  eta = 0.03, tree_method = "hist", grow_policy = "lossguide",
  max_leaves = 31, max_depth = 0, min_child_weight = 100,
  subsample = 0.8, colsample_bytree = 0.8,
  monotone_constraints = paste0("(", paste(WP_MONOTONE, collapse = ","), ")")
)
WP_ROUNDS <- 1000
