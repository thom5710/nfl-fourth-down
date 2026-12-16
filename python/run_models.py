"""Train the models on 2014-2025 and score every fourth down from 2018 through the latest 2026 week.

Writes:
  outputs/intermediate/decisions_py.parquet   one row per fourth down (git-ignored)
  outputs/tables/model_checks_py.csv          how well each model holds up on 2026
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

import config as C
import fourth_down as fd

INTER = C.OUT_DIR / "intermediate"


def main():
    INTER.mkdir(parents=True, exist_ok=True)
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    seasons = sorted(set(C.TRAIN_SEASONS) | set(C.EVAL_SEASONS))
    raw = fd.add_features(fd.load_seasons(seasons))
    plays = fd.snaps(raw)
    train = plays[plays["season"].isin(C.TRAIN_SEASONS)]
    print(f"training snaps: {len(train):,}")

    models = {
        "wp": fd.fit_wp(train),
        "conv": fd.fit_conversion(train),
        "fg": fd.fit_fg(train),
        "gain": fd.gain_table(train),
        "punt": fd.punt_table(raw[raw["season"].isin(C.TRAIN_SEASONS)]),
        "kickoff": fd.kickoff_table(raw),
    }
    print("conversion coefficients:\n", models["conv"].params.round(4))
    print("kickoff start by season:\n", models["kickoff"].round(1))

    # ---- hold-out checks on 2026 (none of these models saw 2026)
    test = plays[(plays["season"] == C.RANK_SEASON) & (plays["pos_win"] >= 0)].dropna(subset=fd.BASE_FEATURES)
    p = fd.wp(models["wp"], test)
    checks = [
        ("wp_auc_2026", roc_auc_score(test["pos_win"], p)),
        ("wp_brier_2026", brier_score_loss(test["pos_win"], p)),
        ("wp_logloss_2026", log_loss(test["pos_win"], p)),
        ("wp_corr_with_nflfastR_vegas_wp", np.corrcoef(p, test["vegas_wp"].fillna(0.5))[0, 1]),
        ("nflfastR_vegas_wp_brier_2026", brier_score_loss(test["pos_win"], test["vegas_wp"].fillna(0.5))),
    ]
    # The hardest spot for any WP model: one-score games in the last 8 minutes.
    late = (test["qtr"] == 4) & (test["game_seconds_remaining"] < 480) & (test["score_diff"].abs() <= 8)
    vw = test["vegas_wp"].fillna(0.5)
    checks += [("late_close_plays_2026", int(late.sum())),
               ("late_close_wp_brier_2026", brier_score_loss(test["pos_win"][late], p[late.values])),
               ("late_close_nflfastR_brier_2026", brier_score_loss(test["pos_win"][late], vw[late])),
               ("late_close_mean_abs_gap_vs_nflfastR", np.abs(p[late.values] - vw[late]).mean())]
    go26 =plays[(plays["season"] == C.RANK_SEASON) & (plays["down"] == 4)
                 & plays["play_type"].isin(["pass", "run"])]
    y = ((go26["first_down"] == 1) | ((go26["touchdown"] == 1) & (go26["td_team"] == go26["posteam"])))
    pc = models["conv"].predict(fd.conv_design(go26["ydstogo"], go26["yardline_100"], np.ones(len(go26))))
    checks += [("fourth_down_attempts_2026", len(go26)),
               ("conversion_rate_actual_2026", y.mean()),
               ("conversion_rate_predicted_2026", pc.mean())]
    fg26 = plays[(plays["season"] == C.RANK_SEASON) & (plays["play_type"] == "field_goal")]
    checks += [("fg_rate_actual_2026", (fg26["field_goal_result"] == "made").mean()),
               ("fg_rate_predicted_2026", fd.fg_prob(models["fg"], fg26["kick_distance"]).mean())]
    checks = pd.DataFrame(checks, columns=["check", "value"])
    checks.to_csv(C.TABLE_DIR / "model_checks_py.csv", index=False)
    print(checks.to_string(index=False))

    # ---- score every fourth down 2018-2026 where the coach went, punted or kicked
    fourth = plays[plays["season"].isin(C.EVAL_SEASONS) & (plays["down"] == 4)
                   & plays["play_type"].isin(["pass", "run", "punt", "field_goal"])
                   & (plays["season_type"] == "REG")].dropna(subset=fd.BASE_FEATURES)
    dec = fd.judge(fd.score_decisions(fourth, models))
    dec.to_parquet(INTER / "decisions_py.parquet", index=False)
    print(f"scored fourth downs: {len(dec):,}")


if __name__ == "__main__":
    main()
