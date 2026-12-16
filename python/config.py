"""Settings shared by every step of the Python pipeline.

The R version (r/config.R) uses the same numbers, so the two can be compared
play by play.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "outputs"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"

# nflverse publishes one play-by-play file per season on GitHub releases.
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"

# Seasons used to train the win probability, conversion and kicking models.
# 2026 is held out so the ranking season is never scored by a model that saw it.
TRAIN_SEASONS = list(range(2014, 2026))

# Seasons I score fourth-down decisions for (the league trend) and the ranking season.
EVAL_SEASONS = list(range(2018, 2027))
RANK_SEASON = 2026

# A "clear" call: one option beats the next best by at least this much win probability.
CLEAR_EDGE = 0.02

# Only judge decisions made while the game was still in doubt.
MIN_WP, MAX_WP = 0.05, 0.95

# Rough seconds each option takes off the clock (a simplification, see README).
SECONDS_GO, SECONDS_PUNT, SECONDS_FG = 6, 8, 6

# Longest field goal I treat as a real option (kick distance in yards).
MAX_FG_DISTANCE = 65

# Win probability model features, always from the offense's point of view.
WP_FEATURES = [
    "score_diff", "game_seconds_remaining", "half_seconds_remaining",
    "yardline_100", "down", "ydstogo",
    "pos_timeouts", "def_timeouts", "receive_2h_ko",
    "pos_spread", "is_home",
    # Two engineered features borrowed from nflfastR's public WP model: a lead
    # matters more as time runs out, and the pre-game spread matters less.
    "diff_time_ratio", "spread_time",
]
# The model must agree that more points and a bigger spread never lower win probability.
WP_MONOTONE = [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1]

WP_PARAMS = dict(
    learning_rate=0.03, num_leaves=31, min_child_samples=500,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    n_estimators=1000, random_state=545,
)
