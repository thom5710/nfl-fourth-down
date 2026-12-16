"""Fourth-down decision model: what each choice was worth in win probability.

For every fourth down I estimate the offense's win probability (WP) under each
option, then compare it with what the coach actually did:

    go for it   = P(convert) * WP(after a conversion) + P(fail) * WP(turnover on downs)
    punt        = WP(opponent starts at the expected spot after a punt)
    field goal  = P(make) * WP(up 3, opponent receives) + P(miss) * WP(opponent ball at the kick spot)

Four small models feed that math, all trained on 2014-2025 seasons only:
    1. win probability (gradient boosted trees),
    2. conversion probability on 3rd/4th down (logistic regression),
    3. field goal make probability by distance (logistic regression),
    4. lookup tables: average gain on a conversion, field position after a punt,
       and field position after a kickoff.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
import statsmodels.api as sm

import config as C

BASE_FEATURES = [f for f in C.WP_FEATURES if f not in ("diff_time_ratio", "spread_time")]
SNAP_TYPES = ["pass", "run", "punt", "field_goal", "qb_kneel", "qb_spike"]


# ---------------------------------------------------------------- data prep
def load_seasons(seasons):
    cols = [
        "game_id", "play_id", "season", "week", "season_type", "home_team", "away_team",
        "posteam", "defteam", "home_coach", "away_coach", "qtr", "down", "ydstogo",
        "yardline_100", "game_seconds_remaining", "half_seconds_remaining",
        "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining",
        "home_opening_kickoff", "spread_line", "result", "play_type", "first_down",
        "touchdown", "td_team", "yards_gained", "field_goal_result", "kick_distance",
        "qb_kneel", "qb_spike", "goal_to_go", "desc", "vegas_wp",
    ]
    frames = [pd.read_parquet(C.RAW_DIR / f"play_by_play_{s}.parquet", columns=cols) for s in seasons]
    return pd.concat(frames, ignore_index=True)


def add_features(df):
    """Put every play in the offense's point of view."""
    df = df.copy()
    df["is_home"] = (df["posteam"] == df["home_team"]).astype(int)
    df["score_diff"] = df["score_differential"]
    df["pos_spread"] = np.where(df["is_home"] == 1, df["spread_line"], -df["spread_line"])
    df["pos_timeouts"] = df["posteam_timeouts_remaining"]
    df["def_timeouts"] = df["defteam_timeouts_remaining"]
    # The team that did not receive the opening kickoff receives the second-half one.
    home_gets_2h = df["home_opening_kickoff"] == 1
    pos_gets_2h = np.where(df["is_home"] == 1, home_gets_2h, ~home_gets_2h)
    df["receive_2h_ko"] = ((df["qtr"] <= 2) & pos_gets_2h).astype(int)
    df["coach"] = np.where(df["is_home"] == 1, df["home_coach"], df["away_coach"])
    # Label: did the offense win? (result is home score minus away score)
    df["pos_win"] = np.where(df["is_home"] == 1, df["result"] > 0, df["result"] < 0).astype(int)
    df.loc[df["result"] == 0, "pos_win"] = -1  # ties, dropped from training
    return df


def snaps(df):
    """Regulation scrimmage snaps with a valid down."""
    return df[df["down"].notna() & (df["qtr"] <= 4) & df["play_type"].isin(SNAP_TYPES)
              & df["posteam"].notna()].copy()


# ---------------------------------------------------------------- models
def fit_wp(train):
    t = time_features(train[train["pos_win"] >= 0]).dropna(subset=C.WP_FEATURES)
    model = lgb.LGBMClassifier(monotone_constraints=C.WP_MONOTONE, verbose=-1, **C.WP_PARAMS)
    model.fit(t[C.WP_FEATURES], t["pos_win"])
    return model


def time_features(states):
    """nflfastR-style interactions: elapsed share of the game drives both."""
    st = states.copy()
    elapsed = (3600 - st["game_seconds_remaining"]) / 3600
    st["diff_time_ratio"] = st["score_diff"] / np.exp(-4 * elapsed)
    st["spread_time"] = st["pos_spread"] * np.exp(-4 * elapsed)
    return st


def wp(model, states):
    return model.predict_proba(time_features(states)[C.WP_FEATURES])[:, 1]


def conv_design(ydstogo, yardline_100, is_fourth):
    ytg = np.asarray(ydstogo, dtype=float)
    return pd.DataFrame({
        "const": 1.0,
        "log_ytg": np.log(ytg),
        "ytg": ytg,
        "yardline_100": np.asarray(yardline_100, dtype=float),
        "is_fourth": np.asarray(is_fourth, dtype=float),
    })


def fit_conversion(train):
    """P(first down or touchdown) on 3rd/4th-down runs and passes, 20 yards or less to go."""
    t = train[train["down"].isin([3, 4]) & train["play_type"].isin(["pass", "run"])
              & (train["ydstogo"] <= 20)]
    y = ((t["first_down"] == 1) | ((t["touchdown"] == 1) & (t["td_team"] == t["posteam"]))).astype(int)
    X = conv_design(t["ydstogo"], t["yardline_100"], t["down"] == 4)
    return sm.GLM(y.values, X, family=sm.families.Binomial()).fit()


def fit_fg(train):
    """P(make) by kick distance, recent seasons only (kickers keep getting better)."""
    t = train[(train["play_type"] == "field_goal") & (train["season"] >= 2018)
              & train["kick_distance"].notna()]
    y = (t["field_goal_result"] == "made").astype(int)
    d = t["kick_distance"].astype(float)
    X = pd.DataFrame({"const": 1.0, "dist": d, "dist2": d ** 2})
    return sm.GLM(y.values, X, family=sm.families.Binomial()).fit()


def fg_prob(model, kick_distance):
    d = np.asarray(kick_distance, dtype=float)
    return model.predict(pd.DataFrame({"const": 1.0, "dist": d, "dist2": d ** 2}))


def gain_table(train):
    """Average yards gained on a successful 3rd/4th-down conversion, by yards to go (1-15)."""
    t = train[train["down"].isin([3, 4]) & train["play_type"].isin(["pass", "run"])
              & (train["first_down"] == 1)]
    t = t.assign(ytg=t["ydstogo"].clip(upper=15))
    return t.groupby("ytg")["yards_gained"].mean()


def next_snap(df):
    """For each play, the next scrimmage snap in the same game (who has the ball, and where)."""
    s = df[df["down"].notna() & df["play_type"].isin(SNAP_TYPES)][["game_id", "play_id", "posteam", "yardline_100"]]
    s = s.sort_values(["game_id", "play_id"])
    return s


def field_position_after(df, play_type):
    """Receiving team's first-snap yardline_100 after each punt or kickoff."""
    plays = df[df["play_type"] == play_type][["game_id", "play_id", "season", "posteam", "defteam", "yardline_100"]]
    nxt = next_snap(df).rename(columns={"play_id": "next_play_id", "posteam": "next_pos",
                                        "yardline_100": "next_yl"})
    m = pd.merge_asof(plays.sort_values("play_id"), nxt.sort_values("next_play_id"),
                      left_on="play_id", right_on="next_play_id", by="game_id",
                      direction="forward", allow_exact_matches=False)
    # Keep clean changes of possession to the team that was kicked to.
    # nflverse lists the punting team as posteam on punts, but the receiving team on kickoffs.
    receiver = m["defteam"] if play_type == "punt" else m["posteam"]
    m = m[m["next_pos"] == receiver]
    return m


def punt_table(train):
    """Expected opponent yardline_100 after a punt, by the punting team's yardline_100."""
    m = field_position_after(train[train["season"] >= 2018], "punt")
    raw = m.groupby("yardline_100")["next_yl"].mean()
    full = raw.reindex(range(1, 100)).interpolate(limit_direction="both")
    return full.rolling(5, center=True, min_periods=1).mean()


def kickoff_table(df):
    """Average starting yardline_100 after a kickoff, by season (the kickoff rules changed in 2024 and 2025)."""
    m = field_position_after(df, "kickoff")
    return m.groupby("season")["next_yl"].mean()


# ---------------------------------------------------------------- decision math
def opponent_state(s, opp_yardline, points_added, seconds):
    """State for the other team taking over after this play."""
    o = pd.DataFrame(index=s.index)
    o["score_diff"] = -(s["score_diff"] + points_added)
    o["game_seconds_remaining"] = (s["game_seconds_remaining"] - seconds).clip(lower=0)
    o["half_seconds_remaining"] = (s["half_seconds_remaining"] - seconds).clip(lower=0)
    o["yardline_100"] = opp_yardline
    o["down"] = 1
    o["ydstogo"] = np.minimum(10, opp_yardline)
    o["pos_timeouts"] = s["def_timeouts"]
    o["def_timeouts"] = s["pos_timeouts"]
    o["receive_2h_ko"] = ((s["qtr"] <= 2) & (s["receive_2h_ko"] == 0)).astype(int)
    o["pos_spread"] = -s["pos_spread"]
    o["is_home"] = 1 - s["is_home"]
    return o


def score_decisions(fourth, m):
    """Win probability under go / punt / field goal for each fourth-down play."""
    s = fourth
    yl = s["yardline_100"].astype(float)
    ko_yl = s["season"].map(m["kickoff"]).fillna(m["kickoff"].iloc[-1]).values

    # Go for it.
    p_conv = m["conv"].predict(conv_design(s["ydstogo"], yl, np.ones(len(s)))).values
    gain = s["ydstogo"].clip(upper=15).map(m["gain"]).values
    gain = np.maximum(gain, s["ydstogo"].values)  # a conversion gains at least the line to gain
    new_yl = yl.values - gain
    is_td = (new_yl <= 0) | ((s["goal_to_go"].values == 1) & (s["ydstogo"].values >= yl.values))
    new_yl = np.clip(new_yl, 1, 99)
    own = s[BASE_FEATURES].copy()
    own["yardline_100"] = new_yl
    own["down"] = 1
    own["ydstogo"] = np.minimum(10, new_yl)
    own["game_seconds_remaining"] = (s["game_seconds_remaining"] - C.SECONDS_GO).clip(lower=0)
    own["half_seconds_remaining"] = (s["half_seconds_remaining"] - C.SECONDS_GO).clip(lower=0)
    wp_first_down = wp(m["wp"], own)
    wp_td = 1 - wp(m["wp"], opponent_state(s, ko_yl, 7, C.SECONDS_GO))
    wp_success = np.where(is_td, wp_td, wp_first_down)
    wp_fail = 1 - wp(m["wp"], opponent_state(s, np.clip(100 - yl.values, 1, 99), 0, C.SECONDS_GO))
    wp_go = p_conv * wp_success + (1 - p_conv) * wp_fail

    # Punt (not an option inside the opponent's 30 in practice; still computed).
    punt_yl = yl.astype(int).clip(1, 99).map(m["punt"]).values
    wp_punt = 1 - wp(m["wp"], opponent_state(s, np.clip(punt_yl, 1, 99), 0, C.SECONDS_PUNT))

    # Field goal.
    dist = yl.values + 18
    p_make = fg_prob(m["fg"], dist).values
    wp_make = 1 - wp(m["wp"], opponent_state(s, ko_yl, 3, C.SECONDS_FG))
    miss_yl = np.minimum(100 - (yl.values + 8), 80)  # spot of the kick, or the 20 if inside it
    wp_miss = 1 - wp(m["wp"], opponent_state(s, miss_yl, 0, C.SECONDS_FG))
    wp_fg = np.where(dist <= C.MAX_FG_DISTANCE, p_make * wp_make + (1 - p_make) * wp_miss, np.nan)
    # Punting from the opponent's 35 or closer is not a real choice; drop it there.
    wp_punt = np.where(yl.values >= 35, wp_punt, np.nan)

    out = s[["game_id", "play_id", "season", "week", "posteam", "coach", "qtr",
             "ydstogo", "yardline_100", "score_diff", "game_seconds_remaining", "play_type", "desc"]].copy()
    out["wp_before"] = wp(m["wp"], s)
    out["p_convert"] = p_conv
    out["p_fg_make"] = np.where(dist <= C.MAX_FG_DISTANCE, p_make, np.nan)
    out["wp_go"], out["wp_punt"], out["wp_fg"] = wp_go, wp_punt, wp_fg
    return out


def judge(dec):
    """Add the recommendation, its margin, the coach's choice, and the cost of that choice."""
    opts = dec[["wp_go", "wp_punt", "wp_fg"]].to_numpy()
    names = np.array(["go", "punt", "fg"])
    filled = np.where(np.isnan(opts), -np.inf, opts)
    order = np.argsort(-filled, axis=1)
    best = filled[np.arange(len(dec)), order[:, 0]]
    second = filled[np.arange(len(dec)), order[:, 1]]
    dec = dec.copy()
    dec["best"] = names[order[:, 0]]
    dec["edge"] = best - second
    dec["choice"] = dec["play_type"].map({"pass": "go", "run": "go", "punt": "punt", "field_goal": "fg"})
    chosen = dec.apply(lambda r: r[f"wp_{r['choice']}"], axis=1)
    # If the coach chose something I treat as unavailable (e.g. a 66-yard try), cost is vs the best.
    dec["wp_chosen"] = chosen
    dec["wp_lost"] = (best - chosen).clip(lower=0).fillna(0)
    dec["in_doubt"] = dec["wp_before"].between(C.MIN_WP, C.MAX_WP)
    dec["clear_go"] = (dec["best"] == "go") & (dec["edge"] >= C.CLEAR_EDGE)
    return dec
