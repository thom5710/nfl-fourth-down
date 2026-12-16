# Train the models on 2014-2025 and score every fourth down 2018-2026 (R version).
# Run from the repo root:  Rscript r/run_models.R
# Writes outputs/intermediate/decisions_r.parquet and outputs/tables/model_checks_r.csv

source("r/config.R")
source("r/fourth_down.R")

dir.create(INTER_DIR, recursive = TRUE, showWarnings = FALSE)
dir.create(TABLE_DIR, recursive = TRUE, showWarnings = FALSE)

# Download anything missing (the current season is always refreshed).
dir.create(RAW_DIR, recursive = TRUE, showWarnings = FALSE)
for (s in sort(unique(c(TRAIN_SEASONS, EVAL_SEASONS)))) {
  dest <- file.path(RAW_DIR, sprintf("play_by_play_%d.parquet", s))
  if (!file.exists(dest)) download.file(sprintf(PBP_URL, s), dest, mode = "wb", quiet = TRUE)
}

raw <- add_features(load_seasons(sort(unique(c(TRAIN_SEASONS, EVAL_SEASONS)))))
plays <- snaps(raw)
train <- plays |> filter(season %in% TRAIN_SEASONS)
cat(sprintf("training snaps: %s\n", format(nrow(train), big.mark = ",")))

models <- list(
  wp = fit_wp(train),
  conv = fit_conversion(train),
  fg = fit_fg(train),
  gain = gain_table(train),
  punt = punt_table(raw |> filter(season %in% TRAIN_SEASONS)),
  kickoff = kickoff_table(raw)
)
print(round(coef(models$conv), 4))

# ---- hold-out checks on 2026
test <- plays |> filter(season == RANK_SEASON, pos_win >= 0) |> drop_na(all_of(BASE_FEATURES))
p <- wp(models$wp, test)
brier <- function(y, p) mean((y - p)^2)
auc <- function(y, p) {  # rank-based AUC (Mann-Whitney)
  r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
vw <- ifelse(is.na(test$vegas_wp), 0.5, test$vegas_wp)
go26 <- plays |> filter(season == RANK_SEASON, down == 4, play_type %in% c("pass", "run"))
y26 <- go26$first_down %in% 1 | (go26$touchdown %in% 1 & coalesce(go26$td_team == go26$posteam, FALSE))
fg26 <- plays |> filter(season == RANK_SEASON, play_type == "field_goal")
checks <- data.frame(
  check = c("wp_auc_2026", "wp_brier_2026", "wp_corr_with_nflfastR_vegas_wp",
            "nflfastR_vegas_wp_brier_2026", "fourth_down_attempts_2026",
            "conversion_rate_actual_2026", "conversion_rate_predicted_2026",
            "fg_rate_actual_2026", "fg_rate_predicted_2026"),
  value = c(auc(test$pos_win, p), brier(test$pos_win, p), cor(p, vw),
            brier(test$pos_win, vw), nrow(go26), mean(y26),
            mean(predict(models$conv, conv_design(go26$ydstogo, go26$yardline_100, rep(1, nrow(go26))), type = "response")),
            mean(fg26$field_goal_result %in% "made"), mean(fg_prob(models$fg, fg26$kick_distance)))
)
write.csv(checks, file.path(TABLE_DIR, "model_checks_r.csv"), row.names = FALSE)
print(checks)

# ---- score every regular-season fourth down 2018-2026
fourth <- plays |>
  filter(season %in% EVAL_SEASONS, down == 4, play_type %in% c("pass", "run", "punt", "field_goal"),
         season_type == "REG") |>
  drop_na(all_of(BASE_FEATURES)) |>
  as.data.frame()
dec <- judge(score_decisions(fourth, models))
write_parquet(dec, file.path(INTER_DIR, "decisions_r.parquet"))
cat(sprintf("scored fourth downs: %s\n", format(nrow(dec), big.mark = ",")))
