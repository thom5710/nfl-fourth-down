"""Headline graphic for sharing (4:5 portrait, sized for LinkedIn).

Top: a football field. Each cell is a fourth-down situation (field position x yards to go).
     Cell color = what the model says (orange: go for it, blue: kick).
     Cell number = how often 2026 coaches actually went for it there.
Bottom: the coaches who went for it most and least when the call was clear.

Usage: python python/headline_card.py   (after run_models.py)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

import config as C

# Light, muted palette: off-white page, dark text, one warm and one cool color.
BG, TURF, LINE = "#fafaf7", "#f1f1ec", "#d6d6cf"
INK, INK2 = "#1a1a1a", "#5f5f5a"
GO, KICK, MID, TRACK = "#c0623a", "#4a7bb0", "#d9d8d2", "#e8e7e1"
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]

# Diverging scale: blue = kick, neutral grey at even, orange = go.
CMAP = LinearSegmentedColormap.from_list("kick_go", [KICK, MID, GO])

YTG_BINS = [(1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4-5"), (6, 7, "6-7"), (8, 10, "8-10")]
MIN_PLAYS = 6


def field_grid(d):
    """Cells: 5-yard field bins from the own 20 to the goal line x yards-to-go groups."""
    d = d[(d["yardline_100"] <= 80)].copy()
    d["xbin"] = ((80 - d["yardline_100"]) // 5).clip(0, 15).astype(int)  # 0 = own 20-24 ... 15 = opp 5-1
    d["ybin"] = -1
    for i, (lo, hi, _) in enumerate(YTG_BINS):
        d.loc[d["ydstogo"].between(lo, hi), "ybin"] = i
    d = d[d["ybin"] >= 0]
    d["go_edge"] = d["wp_go"] - d[["wp_punt", "wp_fg"]].max(axis=1)
    d["went"] = d["choice"] == "go"
    return d.groupby(["xbin", "ybin"]).agg(n=("went", "size"), go_rate=("went", "mean"),
                                           edge=("go_edge", "median")).reset_index()


def draw_field(ax, g, zone):
    ax.set_facecolor(TURF)
    norm = TwoSlopeNorm(vcenter=0, vmin=-0.03, vmax=0.03)
    for _, r in g.iterrows():
        if r["n"] < MIN_PLAYS:
            continue
        x, y = r["xbin"], r["ybin"]
        ax.add_patch(Rectangle((x + 0.06, y + 0.06), 0.88, 0.88, color=CMAP(norm(np.clip(r["edge"], -0.03, 0.03))),
                               lw=0, zorder=2))
        # Dark numbers on pale cells, white numbers on strong ones.
        strong = abs(r["edge"]) >= 0.015
        ax.text(x + 0.5, y + 0.5, f"{100 * r['go_rate']:.0f}", ha="center", va="center",
                fontsize=8.5, color="white" if strong else INK, fontweight="bold", zorder=3)
    # Yard lines every 10 yards, labelled like a real field.
    for xb, label in [(0, "20"), (2, "30"), (4, "40"), (6, "50"), (8, "40"), (10, "30"), (12, "20"), (14, "10")]:
        ax.axvline(xb, color=LINE, lw=1, zorder=1)
        ax.text(xb, -0.55, label, ha="center", va="center", fontsize=9, color=INK2)
    ax.axvline(16, color=INK, lw=2, zorder=1)
    ax.text(16, -0.55, "GOAL", ha="center", va="center", fontsize=8, color=INK2,
            bbox=dict(facecolor=TURF, edgecolor="none", pad=1.5), zorder=5)
    ax.text(3, -1.25, "◀ own territory", ha="center", fontsize=8, color=INK2)
    ax.text(12, -1.25, "opponent territory ▶", ha="center", fontsize=8, color=INK2)
    ax.set_yticks([i + 0.5 for i in range(len(YTG_BINS))], [b[2] for b in YTG_BINS], fontsize=9, color=INK2)
    ax.set_ylabel("yards to go", color=INK2, fontsize=9)
    # Call out the most timid zone: 4th-and-2 or 3 between the own 25 and midfield.
    ax.add_patch(Rectangle((1.0, 1.0), 5.0, 2.0, fill=False, ec=INK, lw=1.6, ls=(0, (4, 2)), zorder=4))
    ax.text(0.0, 6.85, f"Dashed box: 4th-and-2 or 3 between their own 25 and midfield. The model favored going\n"
            f"in {100 * zone['favored']:.0f}% of these {zone['n']} plays. Coaches went for it {100 * zone['went']:.0f}% of the time.",
            fontsize=8.6, color=INK, fontweight="bold", va="center")
    ax.set_xlim(-0.2, 16.4)
    ax.set_ylim(len(YTG_BINS) + 1.3, -1.5)
    ax.set_xticks([])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def draw_coaches(ax, t, which):
    t = t[t["clear_go_calls"] >= 12]
    t = (t.nlargest(5, "go_rate_clear_go") if which == "most" else t.nsmallest(5, "go_rate_clear_go"))
    t = t.sort_values("go_rate_clear_go", ascending=(which != "most"))
    ax.set_facecolor(BG)
    for i, r in enumerate(t.itertuples()):
        c = GO if which == "most" else KICK
        ax.barh(i, 1, color=TRACK, height=0.38, zorder=1)
        ax.barh(i, r.go_rate_clear_go, color=c, height=0.38, zorder=2)
        ax.text(0, i - 0.42, f"{r.coach}  ·  {r.team}", fontsize=8.5, color=INK, va="center")
        ax.text(1, i - 0.42, f"{r.went} of {r.clear_go_calls}  ({100 * r.go_rate_clear_go:.0f}%)",
                fontsize=8.5, color=INK2, va="center", ha="right")
    ax.set_xlim(0, 1)
    ax.set_ylim(len(t) - 0.5, -0.8)
    ax.axis("off")


def main():
    d = pd.read_parquet(C.OUT_DIR / "intermediate" / "decisions_py.parquet")
    d = d[d["in_doubt"] & (d["season"] == C.RANK_SEASON)]
    t = pd.read_csv(C.TABLE_DIR / f"coach_ranking_{C.RANK_SEASON}.csv")
    tr = pd.read_csv(C.TABLE_DIR / "league_trend.csv")
    clear = d[d["edge"] >= C.CLEAR_EDGE]
    safe_wins = clear.loc[clear["best"] == "go", "wp_lost"].sum()
    rate26 = (clear.loc[clear["best"] == "go", "choice"] == "go").mean()
    # Same weeks of last season, for a fair comparison.
    last = pd.read_parquet(C.OUT_DIR / "intermediate" / "decisions_py.parquet")
    last = last[last["in_doubt"] & last["clear_go"] & (last["season"] == C.RANK_SEASON - 1)
                & (last["week"] <= d["week"].max())]
    prev_wk = (last["choice"] == "go").mean()

    fig = plt.figure(figsize=(7.2, 9), dpi=200, facecolor=BG)
    fig.text(0.06, 0.955, "NFL coaches are punting away wins", fontsize=20, color=INK, fontweight="bold")
    fig.text(0.06, 0.925, f"2026 regular season through Week {int(d['week'].max())}", fontsize=10.5, color=INK2)

    # Hero numbers: two columns, number on top, words underneath
    fig.text(0.06, 0.845, f"{safe_wins:.0f} wins", fontsize=40, color=INK, fontweight="bold")
    fig.text(0.06, 0.825, "given away by punting or kicking\nwhen the math said go for it", fontsize=10,
             color=INK, va="top")
    fig.text(0.54, 0.845, f"{100 * rate26:.0f}%", fontsize=40, color=INK, fontweight="bold")
    fig.text(0.54, 0.825, f"of clear go calls where coaches went\nfor it, down from {100 * prev_wk:.0f}% at this point in 2025",
             fontsize=10, color=INK, va="top")

    ax = fig.add_axes([0.08, 0.345, 0.88, 0.365])
    z = d[d["yardline_100"].between(50, 75) & d["ydstogo"].between(2, 3)]
    z_edge = z["wp_go"] - z[["wp_punt", "wp_fg"]].max(axis=1)
    zone = {"n": len(z), "favored": (z_edge > 0).mean(), "went": (z["choice"] == "go").mean()}
    draw_field(ax, field_grid(d), zone)
    fig.text(0.06, 0.745, "Where they hold back", fontsize=13, color=INK, fontweight="bold")
    fig.text(0.06, 0.725, "Color = what my model says.  Number = % of the time 2026 coaches went for it.",
             fontsize=8.5, color=INK2)
    # Legend chips
    for x, col, lab in [(0.62, GO, "go for it"), (0.76, MID, "toss-up"), (0.885, KICK, "kick")]:
        fig.patches.append(Rectangle((x, 0.747), 0.018, 0.014, color=col, transform=fig.transFigure, figure=fig))
        fig.text(x + 0.024, 0.748, lab, fontsize=8.5, color=INK2)

    fig.text(0.06, 0.322, "When the call was clearly go", fontsize=13, color=INK, fontweight="bold")
    fig.text(0.06, 0.302, "Share of clear go-for-it calls where the coach went for it (12+ such calls)",
             fontsize=8.5, color=INK2)
    fig.text(0.06, 0.283, "WENT FOR IT MOST", fontsize=8.5, color=INK2, fontweight="bold")
    fig.text(0.54, 0.283, "WENT FOR IT LEAST", fontsize=8.5, color=INK2, fontweight="bold")
    draw_coaches(fig.add_axes([0.06, 0.075, 0.40, 0.20]), t, "most")
    draw_coaches(fig.add_axes([0.54, 0.075, 0.40, 0.20]), t, "least")

    prev = tr.loc[tr["season"] == C.RANK_SEASON - 1, "go_rate_clear_go"].iat[0]
    fig.text(0.06, 0.03, f"Clear call: one option beats the next by 2+ points of win probability, game in doubt. "
             f"Full-season 2025: {100 * prev:.0f}%.\nModel trained on 2014-2025 nflverse play-by-play, "
             "built in Python and R. Cells with fewer than 6 plays left blank.", fontsize=7, color=INK2)
    out = C.FIG_DIR / "headline_card.png"
    fig.savefig(out, facecolor=BG)
    print(out)


if __name__ == "__main__":
    main()
