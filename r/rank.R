# Coach ranking and league trend from the R decisions (run r/run_models.R first).
# Run from the repo root:  Rscript r/rank.R

source("r/config.R")
suppressPackageStartupMessages({ library(arrow); library(dplyr) })

d <- read_parquet(file.path(INTER_DIR, "decisions_r.parquet")) |> filter(in_doubt)

trend <- d |>
  group_by(season) |>
  summarise(games = n_distinct(game_id),
            fourth_downs = n(),
            clear_go_calls = sum(clear_go),
            went_on_clear_go = sum(clear_go & choice == "go"),
            go_rate_clear_go = went_on_clear_go / clear_go_calls,
            wins_lost_clear_calls = sum(wp_lost[edge >= CLEAR_EDGE]),
            .groups = "drop") |>
  mutate(wins_lost_per_team_17g = wins_lost_clear_calls / (games * 2) * 17)

coaches <- d |>
  filter(season == RANK_SEASON) |>
  group_by(coach) |>
  summarise(team = names(which.max(table(posteam))),
            games = n_distinct(game_id),
            fourth_downs = n(),
            clear_go_calls = sum(clear_go),
            went = sum(clear_go & choice == "go"),
            go_rate_clear_go = went / clear_go_calls,
            wins_lost_clear_calls = sum(wp_lost[edge >= CLEAR_EDGE]),
            wins_lost_all_calls = sum(wp_lost),
            .groups = "drop") |>
  mutate(wp_lost_per_game_pts = 100 * wins_lost_clear_calls / games) |>
  arrange(wp_lost_per_game_pts) |>
  mutate(rank = row_number(), .before = 1)

write.csv(trend, file.path(TABLE_DIR, "league_trend_r.csv"), row.names = FALSE)
write.csv(coaches, file.path(TABLE_DIR, sprintf("coach_ranking_%d_r.csv", RANK_SEASON)), row.names = FALSE)
print(as.data.frame(trend), digits = 3)
print(as.data.frame(coaches), digits = 3)
