"""Intro chart for the top of the README.

One finding, one chart: how often coaches went for it when the model clearly
said to, Weeks 1-14 of every season so 2026 is compared like for like.
Styled like a newspaper graphic: white background, one accent color for the
point that matters, gray for context, a plain headline and a source line.

Run from the repo root after python/run_models.py:
    python3 python/intro_chart.py
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

import config as C

INK = "#1a1a1a"       # headline and labels
INK2 = "#595959"      # subtitle, axis labels, notes
GRID = "#e3e3e3"
CONTEXT = "#8c8c8c"   # earlier seasons
ACCENT = "#d9541e"    # 2026, the season the story is about

# Inter if it's installed, otherwise matplotlib's default sans.
if any("Inter" in f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "Inter"


def go_rate_by_season(last_week: int) -> pd.Series:
    d = pd.read_parquet(C.OUT_DIR / "intermediate" / "decisions_py.parquet")
    d = d[d["in_doubt"] & d["clear_go"] & (d["week"] <= last_week)]
    return d.groupby("season")["choice"].apply(lambda s: (s == "go").mean())


def main() -> None:
    d = pd.read_parquet(C.OUT_DIR / "intermediate" / "decisions_py.parquet", columns=["season", "week"])
    last_week = int(d.loc[d["season"] == C.RANK_SEASON, "week"].max())
    rate = go_rate_by_season(last_week) * 100
    years = rate.index.tolist()
    prev, cur = rate.loc[C.RANK_SEASON - 1], rate.loc[C.RANK_SEASON]

    fig = plt.figure(figsize=(8, 5), dpi=200, facecolor="white")
    ax = fig.add_axes([0.075, 0.21, 0.80, 0.52])

    # Earlier seasons in gray, the 2025 -> 2026 drop in the accent color.
    ax.plot(years[:-1], rate.iloc[:-1], color=CONTEXT, lw=2, marker="o", ms=5, zorder=3)
    ax.plot(years[-2:], rate.iloc[-2:], color=ACCENT, lw=2.5, zorder=3)
    ax.plot([years[-1]], [cur], color=ACCENT, marker="o", ms=8, zorder=4,
            markeredgecolor="white", markeredgewidth=1.5)

    # Direct labels on the three points the story needs; no legend.
    ax.annotate(f"{rate.iloc[0]:.0f}%", (years[0], rate.iloc[0]), xytext=(0, -16),
                textcoords="offset points", ha="center", fontsize=10, color=INK2)
    ax.annotate(f"{prev:.0f}%", (years[-2], prev), xytext=(0, 9),
                textcoords="offset points", ha="center", fontsize=10, color=INK2)
    ax.annotate(f"{cur:.0f}%", (years[-1], cur), xytext=(9, -4),
                textcoords="offset points", ha="left", fontsize=13, color=INK, fontweight="bold")
    ax.annotate("Biggest one-year\ndrop since 2018", (years[-1] - 0.45, (prev + cur) / 2 - 0.6),
                xytext=(-10, -46), textcoords="offset points", ha="center", fontsize=9.5,
                color=INK2, linespacing=1.3,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkA=2, shrinkB=4))

    ax.set_ylim(0, 50)
    ax.set_yticks(range(0, 51, 10), [f"{v}%" if v == 50 else str(v) for v in range(0, 51, 10)])
    ax.set_xlim(years[0] - 0.4, years[-1] + 0.6)
    ax.set_xticks(years)
    ax.tick_params(length=0, labelsize=9.5, colors=INK2, pad=6)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.spines["bottom"].set_linewidth(0.8)

    # Thin rule above the headline, the way print graphics frame a chart.
    fig.add_artist(plt.Line2D([0.075, 0.875], [0.965, 0.965], color=INK, lw=1.2, transform=fig.transFigure))
    fig.text(0.075, 0.895, "NFL coaches got more cautious on fourth down this season",
             fontsize=16.5, fontweight="bold", color=INK)
    fig.text(0.075, 0.80,
             "When my model said going for it was clearly the better call, how often did the\n"
             f"coach actually go for it? Regular season, Weeks 1–{last_week} of each year.",
             fontsize=10.5, color=INK2, linespacing=1.4)
    fig.text(0.075, 0.045,
             "“Clearly better”: going for it beats punting or kicking by 2+ points of win probability, game still in doubt.\n"
             "Source: nflverse play-by-play. Model and chart: Percy Thomas, github.com/thom5710/nfl-fourth-down",
             fontsize=7.8, color=INK2, linespacing=1.5)

    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = C.FIG_DIR / "intro_chart.png"
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
