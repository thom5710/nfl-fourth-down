# Fourth-down decision model in R: the same math as python/fourth_down.py.
#
#   go for it  = P(convert) * WP(after a conversion) + P(fail) * WP(turnover on downs)
#   punt       = WP(opponent starts at the expected spot after a punt)
#   field goal = P(make) * WP(up 3, opponent receives) + P(miss) * WP(opponent ball at the kick spot)
#
# Win probability uses xgboost here (LightGBM in Python); the conversion and
# field goal models are plain logistic regressions (glm), so they should match
# Python almost exactly.

suppressPackageStartupMessages({
  library(arrow)
  library(dplyr)
  library(tidyr)
  library(xgboost)
})

SNAP_TYPES <- c("pass", "run", "punt", "field_goal", "qb_kneel", "qb_spike")
PBP_COLS <- c(
  "game_id", "play_id", "season", "week", "season_type", "home_team", "away_team",
  "posteam", "defteam", "home_coach", "away_coach", "qtr", "down", "ydstogo",
  "yardline_100", "game_seconds_remaining", "half_seconds_remaining",
  "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining",
  "home_opening_kickoff", "spread_line", "result", "play_type", "first_down",
  "touchdown", "td_team", "yards_gained", "field_goal_result", "kick_distance",
  "qb_kneel", "qb_spike", "goal_to_go", "desc", "vegas_wp"
)

# ------------------------------------------------------------------ data prep
load_seasons <- function(seasons) {
  bind_rows(lapply(seasons, function(s) {
    read_parquet(file.path(RAW_DIR, sprintf("play_by_play_%d.parquet", s)), col_select = all_of(PBP_COLS)) |>
      mutate(across(c(season, week, qtr, down, ydstogo, yardline_100, play_id), as.numeric))
  }))
}

add_features <- function(df) {
  df |>
    mutate(
      is_home = as.integer(posteam == home_team),
      score_diff = score_differential,
      pos_spread = ifelse(is_home == 1, spread_line, -spread_line),
      pos_timeouts = posteam_timeouts_remaining,
      def_timeouts = defteam_timeouts_remaining,
      # The team that did not receive the opening kickoff receives the second-half one.
      pos_gets_2h = ifelse(is_home == 1, home_opening_kickoff == 1, home_opening_kickoff != 1),
      receive_2h_ko = as.integer(qtr <= 2 & pos_gets_2h),
      coach = ifelse(is_home == 1, home_coach, away_coach),
      pos_win = case_when(result == 0 ~ -1L,
                          is_home == 1 ~ as.integer(result > 0),
                          TRUE ~ as.integer(result < 0))
    )
}

snaps <- function(df) {
  df |> filter(!is.na(down), qtr <= 4, play_type %in% SNAP_TYPES, !is.na(posteam))
}

# ------------------------------------------------------------------ models
time_features <- function(st) {
  elapsed <- (3600 - st$game_seconds_remaining) / 3600
  st$diff_time_ratio <- st$score_diff / exp(-4 * elapsed)
  st$spread_time <- st$pos_spread * exp(-4 * elapsed)
  st
}

as_matrix <- function(st) {
  st <- time_features(as.data.frame(st))
  as.matrix(sapply(WP_FEATURES, function(f) as.numeric(st[[f]])))
}

fit_wp <- function(train) {
  t <- train |> filter(pos_win >= 0) |> drop_na(all_of(BASE_FEATURES))
  dtrain <- xgb.DMatrix(as_matrix(t), label = t$pos_win)
  set.seed(545)
  xgb.train(params = WP_PARAMS, data = dtrain, nrounds = WP_ROUNDS, verbose = 0)
}

wp <- function(model, states) {
  m <- as_matrix(states)
  if (nrow(m) == 1) m <- matrix(m, nrow = 1, dimnames = list(NULL, WP_FEATURES))
  predict(model, xgb.DMatrix(m))
}

conv_design <- function(ydstogo, yardline_100, is_fourth) {
  data.frame(log_ytg = log(as.numeric(ydstogo)), ytg = as.numeric(ydstogo),
             yardline_100 = as.numeric(yardline_100), is_fourth = as.numeric(is_fourth))
}

fit_conversion <- function(train) {
  t <- train |> filter(down %in% c(3, 4), play_type %in% c("pass", "run"), ydstogo <= 20)
  y <- as.integer(t$first_down %in% 1 | (t$touchdown %in% 1 & coalesce(t$td_team == t$posteam, FALSE)))
  d <- cbind(y = y, conv_design(t$ydstogo, t$yardline_100, t$down == 4))
  glm(y ~ log_ytg + ytg + yardline_100 + is_fourth, data = d, family = binomial())
}

fit_fg <- function(train) {
  t <- train |> filter(play_type == "field_goal", season >= 2018, !is.na(kick_distance))
  d <- data.frame(y = as.integer(t$field_goal_result %in% "made"), dist = t$kick_distance)
  glm(y ~ dist + I(dist^2), data = d, family = binomial())
}

fg_prob <- function(model, kick_distance) {
  predict(model, newdata = data.frame(dist = as.numeric(kick_distance)), type = "response")
}

gain_table <- function(train) {
  train |>
    filter(down %in% c(3, 4), play_type %in% c("pass", "run"), first_down %in% 1) |>
    mutate(ytg = pmin(ydstogo, 15)) |>
    group_by(ytg) |> summarise(gain = mean(yards_gained, na.rm = TRUE), .groups = "drop")
}

# Receiving team's first snap after each punt or kickoff.
field_position_after <- function(df, kick_type) {
  df |>
    arrange(game_id, play_id) |>
    group_by(game_id) |>
    mutate(is_snap = !is.na(down) & play_type %in% SNAP_TYPES,
           snap_pos = ifelse(is_snap, posteam, NA),
           snap_yl = ifelse(is_snap, yardline_100, NA),
           next_pos = lead(snap_pos), next_yl = lead(snap_yl)) |>
    fill(next_pos, next_yl, .direction = "up") |>
    ungroup() |>
    filter(play_type == kick_type) |>
    # nflverse lists the punting team as posteam on punts, but the receiving team on kickoffs.
    mutate(receiver = if (kick_type == "punt") defteam else posteam) |>
    filter(!is.na(next_pos), next_pos == receiver)
}

punt_table <- function(train) {
  m <- field_position_after(train |> filter(season >= 2018), "punt")
  raw <- m |> group_by(yardline_100) |> summarise(next_yl = mean(next_yl), .groups = "drop")
  full <- approx(raw$yardline_100, raw$next_yl, xout = 1:99, rule = 2)$y
  # 5-yard centered rolling mean, same as pandas rolling(5, center=True, min_periods=1)
  smooth <- sapply(1:99, function(i) mean(full[max(1, i - 2):min(99, i + 2)]))
  setNames(smooth, 1:99)
}

kickoff_table <- function(df) {
  m <- field_position_after(df, "kickoff")
  k <- m |> group_by(season) |> summarise(next_yl = mean(next_yl), .groups = "drop")
  setNames(k$next_yl, k$season)
}

# ------------------------------------------------------------------ decision math
opponent_state <- function(s, opp_yardline, points_added, seconds) {
  data.frame(
    score_diff = -(s$score_diff + points_added),
    game_seconds_remaining = pmax(s$game_seconds_remaining - seconds, 0),
    half_seconds_remaining = pmax(s$half_seconds_remaining - seconds, 0),
    yardline_100 = opp_yardline,
    down = 1,
    ydstogo = pmin(10, opp_yardline),
    pos_timeouts = s$def_timeouts,
    def_timeouts = s$pos_timeouts,
    receive_2h_ko = as.integer(s$qtr <= 2 & s$receive_2h_ko == 0),
    pos_spread = -s$pos_spread,
    is_home = 1 - s$is_home
  )
}

score_decisions <- function(s, m) {
  yl <- as.numeric(s$yardline_100)
  ko_yl <- unname(m$kickoff[as.character(s$season)])
  ko_yl[is.na(ko_yl)] <- tail(m$kickoff, 1)

  # Go for it
  p_conv <- predict(m$conv, newdata = conv_design(s$ydstogo, yl, rep(1, nrow(s))), type = "response")
  gain <- m$gain$gain[match(pmin(s$ydstogo, 15), m$gain$ytg)]
  gain <- pmax(gain, s$ydstogo)
  new_yl <- yl - gain
  is_td <- (new_yl <= 0) | (s$goal_to_go %in% 1 & s$ydstogo >= yl)
  new_yl <- pmin(pmax(new_yl, 1), 99)
  own <- s[, BASE_FEATURES]
  own$yardline_100 <- new_yl
  own$down <- 1
  own$ydstogo <- pmin(10, new_yl)
  own$game_seconds_remaining <- pmax(s$game_seconds_remaining - SECONDS_GO, 0)
  own$half_seconds_remaining <- pmax(s$half_seconds_remaining - SECONDS_GO, 0)
  wp_first_down <- wp(m$wp, own)
  wp_td <- 1 - wp(m$wp, opponent_state(s, ko_yl, 7, SECONDS_GO))
  wp_success <- ifelse(is_td, wp_td, wp_first_down)
  wp_fail <- 1 - wp(m$wp, opponent_state(s, pmin(pmax(100 - yl, 1), 99), 0, SECONDS_GO))
  wp_go <- p_conv * wp_success + (1 - p_conv) * wp_fail

  # Punt
  punt_yl <- unname(m$punt[pmin(pmax(as.integer(yl), 1), 99)])
  wp_punt <- 1 - wp(m$wp, opponent_state(s, pmin(pmax(punt_yl, 1), 99), 0, SECONDS_PUNT))
  wp_punt <- ifelse(yl >= 35, wp_punt, NA)   # punting from the opponent's 34 or closer isn't a real choice

  # Field goal
  dist <- yl + 18
  p_make <- fg_prob(m$fg, dist)
  wp_make <- 1 - wp(m$wp, opponent_state(s, ko_yl, 3, SECONDS_FG))
  miss_yl <- pmin(100 - (yl + 8), 80)
  wp_miss <- 1 - wp(m$wp, opponent_state(s, miss_yl, 0, SECONDS_FG))
  wp_fg <- ifelse(dist <= MAX_FG_DISTANCE, p_make * wp_make + (1 - p_make) * wp_miss, NA)

  s |>
    select(game_id, play_id, season, week, posteam, coach, qtr, ydstogo, yardline_100,
           score_diff, game_seconds_remaining, play_type, desc) |>
    mutate(wp_before = wp(m$wp, s), p_convert = p_conv,
           p_fg_make = ifelse(dist <= MAX_FG_DISTANCE, p_make, NA),
           wp_go = wp_go, wp_punt = wp_punt, wp_fg = wp_fg)
}

judge <- function(dec) {
  opts <- as.matrix(dec[, c("wp_go", "wp_punt", "wp_fg")])
  filled <- ifelse(is.na(opts), -Inf, opts)
  names <- c("go", "punt", "fg")
  best_i <- max.col(filled, ties.method = "first")
  sorted <- t(apply(filled, 1, sort, decreasing = TRUE))
  dec$best <- names[best_i]
  dec$edge <- sorted[, 1] - sorted[, 2]
  dec$choice <- c(pass = "go", run = "go", punt = "punt", field_goal = "fg")[dec$play_type]
  chosen <- opts[cbind(seq_len(nrow(dec)), match(dec$choice, names))]
  dec$wp_chosen <- chosen
  lost <- pmax(sorted[, 1] - chosen, 0)
  dec$wp_lost <- ifelse(is.na(lost), 0, lost)
  dec$in_doubt <- dec$wp_before >= MIN_WP & dec$wp_before <= MAX_WP
  dec$clear_go <- dec$best == "go" & dec$edge >= CLEAR_EDGE
  dec
}
