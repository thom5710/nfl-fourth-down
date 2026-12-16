"""Turn scored fourth downs into the coach ranking, the league trend, and the two charts.

Usage: python python/rank.py   (run python/run_models.py first)
"""
import matplotlib.pyplot as plt
import pandas as pd

import config as C

BLUE, GREY, INK, INK2 = "#257de0", "#b8b8b8", "#191919", "#666666"


def load():
    d = pd.read_parquet(C.OUT_DIR / "intermediate" / "decisions_py.parquet")
    return d[d["in_doubt"]].copy()


def league_trend(d):
    rows = []
    for season, g in d.groupby("season"):
        clear_go = g[g["clear_go"]]
        clear = g[g["edge"] >= C.CLEAR_EDGE]
        rows.append({
            "season": season,
            "games": g["game_id"].nunique(),
            "fourth_downs": len(g),
            "clear_go_calls": len(clear_go),
            "went_on_clear_go": int((clear_go["choice"] == "go").sum()),
            "go_rate_clear_go": (clear_go["choice"] == "go").mean(),
            # Expected wins = sum of win probability lost (1.00 = one full win).
            "wins_lost_clear_calls": clear["wp_lost"].sum(),
            "wins_lost_per_team_17g": clear["wp_lost"].sum() / (g["game_id"].nunique() * 2) * 17,
        })
    return pd.DataFrame(rows)


def coach_table(d, season=C.RANK_SEASON):
    s = d[d["season"] == season]
    rows = []
    for coach, g in s.groupby("coach"):
        clear_go = g[g["clear_go"]]
        clear = g[g["edge"] >= C.CLEAR_EDGE]
        rows.append({
            "coach": coach,
            "team": g["posteam"].mode().iat[0],
            "games": g["game_id"].nunique(),
            "fourth_downs": len(g),
            "clear_go_calls": len(clear_go),
            "went": int((clear_go["choice"] == "go").sum()),
            "go_rate_clear_go": (clear_go["choice"] == "go").mean(),
            "wins_lost_clear_calls": clear["wp_lost"].sum(),
            "wins_lost_all_calls": g["wp_lost"].sum(),
        })
    t = pd.DataFrame(rows)
    t["wp_lost_per_game_pts"] = 100 * t["wins_lost_clear_calls"] / t["games"]
    t = t.sort_values("wp_lost_per_game_pts").reset_index(drop=True)
    t.insert(0, "rank", t.index + 1)
    return t


def worst_calls(d, season=C.RANK_SEASON, n=10):
    s = d[(d["season"] == season) & (d["edge"] >= C.CLEAR_EDGE)]
    cols = ["week", "posteam", "coach", "qtr", "ydstogo", "yardline_100", "score_diff",
            "choice", "best", "wp_go", "wp_punt", "wp_fg", "wp_lost", "desc"]
    return s.sort_values("wp_lost", ascending=False)[cols].head(n)


def chart_coaches(t, path):
    t = t.sort_values("wp_lost_per_game_pts", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 10), dpi=200)
    y = range(len(t))
    ax.barh(y, t["wp_lost_per_game_pts"], color=BLUE, height=0.7)
    labels = [f"{c} ({tm})" for c, tm in zip(t["coach"], t["team"])]
    ax.set_yticks(list(y), labels, fontsize=8.5, color=INK)
    for yi, v, gr, n, w in zip(y, t["wp_lost_per_game_pts"], t["go_rate_clear_go"],
                               t["clear_go_calls"], t["went"]):
        ax.text(v + 0.12, yi, f"{v:.1f}   went {w} of {n}", va="center", fontsize=7.5, color=INK2)
    ax.set_xlabel("Win probability given away per game on clear fourth-down calls (percentage points)",
                  fontsize=8.5, color=INK2)
    ax.set_title("Who leaves the most on the table on fourth down?\n2026 regular season through Week 14",
                 loc="left", fontsize=12, color=INK)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK2, labelsize=8)
    ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, t["wp_lost_per_game_pts"].max() * 1.35)
    fig.text(0.01, 0.005, "Clear call = one option beats the next best by 2+ points of win probability, "
             "game still in doubt (5-95%).\n'Went X of Y' = times the coach went for it when the model "
             "clearly said go. Data: nflverse play-by-play.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def chart_trend(tr, path):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    ax.plot(tr["season"], tr["go_rate_clear_go"] * 100, color=BLUE, linewidth=2, marker="o", markersize=5)
    for s, v in zip(tr["season"], tr["go_rate_clear_go"] * 100):
        if s in (tr["season"].min(), tr["season"].max(), 2025):
            ax.annotate(f"{v:.0f}%", (s, v), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8.5, color=INK)
    ax.set_ylim(0, 60)
    ax.set_ylabel("Went for it when the model clearly said go (%)", fontsize=8.5, color=INK2)
    ax.set_xticks(tr["season"], [str(s) if s < C.RANK_SEASON else f"{s}\n(thru Wk 14)" for s in tr["season"]])
    ax.set_title("Coaches got braver on fourth down through 2025. In 2026 they pulled back.", loc="left",
                 fontsize=12, color=INK)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GREY)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    d = load()
    tr = league_trend(d)
    t = coach_table(d)
    tr.to_csv(C.TABLE_DIR / "league_trend.csv", index=False, float_format="%.4f")
    t.to_csv(C.TABLE_DIR / f"coach_ranking_{C.RANK_SEASON}.csv", index=False, float_format="%.4f")
    worst_calls(d).to_csv(C.TABLE_DIR / f"costliest_calls_{C.RANK_SEASON}.csv", index=False, float_format="%.4f")
    chart_coaches(t, C.FIG_DIR / "coach_ranking_2026.png")
    chart_trend(tr, C.FIG_DIR / "league_trend.png")
    print(tr.round(3).to_string(index=False))
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
