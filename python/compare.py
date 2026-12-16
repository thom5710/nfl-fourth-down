"""Compare the Python and R versions play by play and coach by coach.

Usage: python python/compare.py   (after both pipelines and both rank scripts have run)
Writes outputs/tables/python_vs_r.csv
"""
import pandas as pd
from scipy.stats import spearmanr

import config as C

keys = ["game_id", "play_id"]
py = pd.read_parquet(C.OUT_DIR / "intermediate" / "decisions_py.parquet")
r = pd.read_parquet(C.OUT_DIR / "intermediate" / "decisions_r.parquet")
m = py.merge(r, on=keys, suffixes=("_py", "_r"))

rows = [("plays_python", len(py)), ("plays_r", len(r)), ("plays_matched", len(m))]
for col in ["wp_before", "p_convert", "p_fg_make", "wp_go", "wp_punt", "wp_fg", "edge", "wp_lost"]:
    a, b = m[f"{col}_py"], m[f"{col}_r"]
    ok = a.notna() & b.notna()
    rows.append((f"{col}_mean_abs_diff", (a[ok] - b[ok]).abs().mean()))
    rows.append((f"{col}_corr", a[ok].corr(b[ok])))
rows.append(("same_recommendation_share", (m["best_py"] == m["best_r"]).mean()))
doubt = m["in_doubt_py"] & m["in_doubt_r"]
clear = doubt & (m["edge_py"] >= C.CLEAR_EDGE) & (m["edge_r"] >= C.CLEAR_EDGE)
rows.append(("same_recommendation_share_clear_calls", (m.loc[clear, "best_py"] == m.loc[clear, "best_r"]).mean()))

cp = pd.read_csv(C.TABLE_DIR / f"coach_ranking_{C.RANK_SEASON}.csv")
cr = pd.read_csv(C.TABLE_DIR / f"coach_ranking_{C.RANK_SEASON}_r.csv")
cc = cp.merge(cr, on="coach", suffixes=("_py", "_r"))
rows.append(("coach_rank_spearman", spearmanr(cc["rank_py"], cc["rank_r"]).statistic))
rows.append(("coach_go_rate_spearman", spearmanr(cc["go_rate_clear_go_py"], cc["go_rate_clear_go_r"]).statistic))
rows.append(("coach_rank_max_abs_move", (cc["rank_py"] - cc["rank_r"]).abs().max()))
top5_py = set(cp.nsmallest(5, "rank")["coach"]); top5_r = set(cr.nsmallest(5, "rank")["coach"])
bot5_py = set(cp.nlargest(5, "rank")["coach"]); bot5_r = set(cr.nlargest(5, "rank")["coach"])
rows.append(("top5_overlap", len(top5_py & top5_r)))
rows.append(("bottom5_overlap", len(bot5_py & bot5_r)))

out = pd.DataFrame(rows, columns=["check", "value"])
out.to_csv(C.TABLE_DIR / "python_vs_r.csv", index=False, float_format="%.4f")
print(out.to_string(index=False))
print(cc[["coach", "rank_py", "rank_r", "go_rate_clear_go_py", "go_rate_clear_go_r"]].sort_values("rank_py").to_string(index=False))
