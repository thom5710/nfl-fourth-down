# Fourth-down courage: which NFL coaches punt away wins?

![Headline graphic](outputs/figures/headline_card.png)

## 1. The question

Every broadcast argues about fourth downs. I wanted a number: on the calls where the math clearly says one thing, how often does each coach follow it, and how much win probability does he give away when he doesn't? I also wanted to know whether the league is still getting more aggressive in 2026.

## 2. Data

| | |
|---|---|
| Source | nflverse play-by-play, [github.com/nflverse/nflverse-data/releases](https://github.com/nflverse/nflverse-data/releases) (tag `pbp`) |
| Seasons | 2014–2026 (2026 regular season through Week 14, games of Dec 14) |
| Pulled | December 16, 2026 |
| Size | 13 parquet files, 263 MB, 616,233 plays |
| Scored | 32,799 regular-season fourth downs from 2018–2026 where the offense went for it, punted or kicked |

The raw files are not in the repo. `python/pull_data.py` downloads them, and so does the R script if they are missing.

## 3. Approach

I built the decision model myself instead of borrowing a published one, so I could explain every piece of it. Each fourth down gets three numbers, one per option, and each number is the offense's win probability (WP) if it picks that option:

- **Go for it:** P(convert) × WP after a conversion + P(fail) × WP after a turnover on downs
- **Punt:** WP once the opponent takes over at the average spot after a punt from that yard line
- **Field goal:** P(make) × WP when up 3 and kicking off + P(miss) × WP with the opponent's ball at the spot of the kick

Four pieces feed that math. All of them are trained on 2014–2025, so none of them saw a 2026 play:

1. **Win probability model.** A gradient-boosted classifier (LightGBM in Python, xgboost in R). It uses score, time, field position, down and distance, timeouts, who gets the second-half kickoff, home field and the pre-game spread. I also added two features from nflfastR's public model: the lead scaled by time remaining, and the spread fading as the game goes on. Without them the model was jumpy and a 3-point lead in the first quarter moved WP by anywhere from 4 to 10 points. I also force WP to rise with the lead and with the spread (monotone constraints).
2. **Conversion model.** A logistic regression on 3rd- and 4th-down runs and passes with 20 or fewer yards to go.
3. **Field goal model.** A logistic regression on kick distance, using 2018 onward because kickers keep getting better.
4. **Lookup tables.** These hold the average gain on a successful conversion, the average spot after a punt from each yard line, and the average drive start after a kickoff in each season. That last one matters because the 2024 kickoff rule moved drive starts from about the 26 to about the 30.

Then I make two definitions:

- **A clear call:** the best option beats the second-best by at least 2 points of WP, and the game is still in doubt (pre-snap WP between 5% and 95%).
- **Win probability given away:** best option minus the option the coach chose, added up over his clear calls. A total of 1.00 is one full expected win.

**How I checked it**

- On 2026 plays the WP model has a Brier score of 0.158, against 0.155 for nflfastR's own model, and the two correlate at 0.993 (`outputs/tables/model_checks_py.csv`).
- It predicted a 53.8% conversion rate on 2026 fourth-down tries, and the actual rate was 54.0%.
- I built the whole pipeline a second time in R and compared the two play by play (`outputs/tables/python_vs_r.csv`). The conversion and field goal models match to 13 decimal places. Python and R agree on the recommendation for 99.8% of clear calls, and the coach rankings correlate at 0.96 (Spearman).
- As a check that doesn't use the model at all, I looked at the go rate on 4th-and-1 or 4th-and-2 between a team's own 40 and the opponent's 30. It fell from 76% in 2025 to 69% in 2026.

## 4. Three key findings

1. **The league pulled back in 2026.** On clear go-for-it calls, coaches went for it 27% of the time in 2018 and 41% in 2025, both measured through Week 14. That share fell to 35% in 2026, the biggest one-year drop in the series. The pullback shows most clearly on 4th-and-2 or 3 between a team's own 25 and midfield. My model favored going in 92% of those 146 plays, and coaches went for it in 9% of them.
2. **Most of the damage comes from playing it safe.** Coaches have given away about 21 expected wins on clear calls in 2026, and 92% of that comes from punting or kicking when the model said go. Bad go-for-it attempts barely register.
3. **The coaches who give away the most are clear outliers.** Dan Quinn (WAS) went for it on 6 of 31 clear go calls and gave away 9.5 points of win probability per game. That comes to about 1.2 expected wins in 13 games. Kevin O'Connell (MIN) and DeMeco Ryans (HOU) are next. Joe Brady (BUF), Nick Sirianni (PHI) and Dan Campbell (DET) give away the least. Campbell went on 10 of 16 clear calls. Sirianni ranks high because Philadelphia rarely ends up in those spots (9 clear calls), not because he always goes for it.

## 5. Charts

![Coach ranking](outputs/figures/coach_ranking_2026.png)

![League trend](outputs/figures/league_trend.png)

Tables: `outputs/tables/coach_ranking_2026.csv`, `league_trend.csv`, `costliest_calls_2026.csv`.

## 6. How to run it

```bash
pip install -r requirements.txt
# R: install.packages(c("arrow", "dplyr", "tidyr", "xgboost"))
./run_all.sh            # pull, both pipelines, rank, compare (about a minute after the download)
```

Or one step at a time from the repo root:

```bash
python3 python/pull_data.py      # add --force to re-download everything
python3 python/run_models.py     # train on 2014-2025, score 2018-2026 fourth downs
python3 python/rank.py           # coach ranking, league trend, charts
python3 python/headline_card.py  # the shareable graphic at the top of this page
Rscript r/run_models.R           # same thing in R
Rscript r/rank.R
python3 python/compare.py        # Python vs R, play by play
```

To refresh after a new week, rerun `./run_all.sh`. The current season is always re-downloaded.

## 7. Limitations and what I'd do next

- **Single plays are noisy, and season totals are not.** My WP model is a little less accurate than nflfastR's, especially in one-score games in the last 8 minutes, where it sits about 4 points away from nflfastR on average (Brier 0.168 vs 0.162). I'd trust the rankings and the trend more than any one play in `costliest_calls_2026.csv`.
- **Picking the best of three noisy estimates overstates the loss a little.** That's why the ranking only counts clear calls with an edge of 2 points or more.
- **Coaches have 9 to 38 clear calls each.** A couple of decisions can move a coach several places, so neighbors in the ranking are not really different.
- **Some simplifications.** Each option takes a fixed number of seconds off the clock. A conversion always gains the average yardage. A touchdown is worth 7. Punt return touchdowns and muffs are left out of the punt table. Fake punts and fake field goals count as going for it.
- **Next steps:** check my recommendations against Ben Baldwin's nfl4th model, add bootstrap intervals to each coach's number, include the playoffs, and add Weeks 15–18 once they're played.
