# NFL Props Board: pipeline and refresh runbook

## Where things live
- Code: github.com/dp9291-sys/nfl-board, folder `props/` (branch `props-board`, merged to `main`).
- Claude artifact: "NFL Props Board", slug 225a2edb-d481-44ed-be35-4a3ab298a34d (files: index.html, data.json [plain], history_plan.json; capabilities db, user, downloads).
- Results dashboard artifact: "NFL player props model: backtest results", slug 09b5eddc-fe6e-422a-9bdc-f35f56912056 (Data type; files markets/reliability/seasons JSON made by make_dash_data.py).
- Pages copy: gh-pages branch, folder `props/` (index.html, data.json [ENCRYPTED with board/lock.json], history_plan.json). First deploy went through PR #9 (branch `props-pages`). Once props/ exists on gh-pages, the scheduled refresh commits ONLY props/ files there (same as the ATS board's scheduled rebuilds); until then it updates the `props-pages` branch so the open PR carries fresh data.
- Scheduled task "NFL props board data refresh": Wed and Sat 8:35 PM Phoenix time, runs the weekly refresh below in a fresh session.

## Fresh session setup
1. add_repo dp9291-sys/nfl-board (push), clone, `cd props && pip install -r requirements.txt --break-system-packages`.
2. `python pipeline/pipeline.py` (~6-10 min): downloads nflverse 2018-2026 to props/data/raw, builds features, fits walk-forward models per season (artifacts in props/data/processed/artifacts_<season>.pkl), scores 2021-now (props/out/proj_backtest_*.parquet), writes dashboard JSON (props/out/dash/).
   Network: nflverse release downloads work from the workspace. api.the-odds-api.com and api.open-meteo.com do NOT (weather is then missing from the build; the board says so).

## Weekly refresh (do Tue/Wed for early lines and again Sat night or Sun morning after final injury reports)
1. `python pipeline/download.py 2018 2026 --refresh` (re-pulls the current season, schedules, players).
2. Models refit once a season (`python pipeline/backtest_proj.py <season>` at season start). In-season, features and the league-drift correction update weekly without refitting.
3. Weather: Open-Meteo is blocked in the workspace. `python pipeline/upcoming_outdoor.py` lists outdoor/retractable games; if the AccuWeather connector is available, get each one's kickoff-time forecast and write wx.json as {game_id: {"temp_f", "wind_mph", "precip": 0 or 1}} (retractable roofs: skip unless the forecast is warm and dry). Then
   `python pipeline/build_board.py --days 8 --sims 10000 [--wx wx.json]` → board/data.json (plain), board/data.enc.json (encrypted), board/history_plan.json. Check its printout and QB notes; override a stale depth chart with `--qb NE="Drake Maye"`.
4. Test: `python tests/make_fixtures.py && node tests/test.mjs` (must print ALL PASSED).
5. Claude artifact: publish_files slug above, mode patch, files index.html (if changed), data.json, history_plan.json; base_version from get_artifact.
6. Pages: from origin/gh-pages make branch props-pages, copy board/index.html → props/index.html, board/data.enc.json → props/data.json, board/history_plan.json → props/history_plan.json, push, open PR to gh-pages, send the user the link.
7. Copy any changed pipeline/board/test files into the repo, commit, push `props-board`.

## Edge backtest (once the user sends a line-history file)
1. The user runs "Prop line history download" on the Pages copy (tiers A → B → C, newest seasons first), downloads `nfl-prop-history-YYYY-MM-DD.json`, and sends it.
2. `python pipeline/history_from_board.py <file(s)>` → data/odds/history_props.csv.
3. `python pipeline/backtest_edges.py` → out/edge_report.json, out/edge_rules.json (rules found on 2023-24 and confirmed on 2025-26), out/calibration.pkl, out/edge_bets_close.parquet.
4. Put the tested numbers into the board: in build_board.py set `trust_default` to the model's weight from the info test (`w_model/(w_model+w_market)` in edge_report.json, 0 if the model weight isn't significant), set `tiers` from the confirmed rules, replace `calib` with the blend fits if better, and add the edge results to the dashboard. Rebuild and redeploy.
   Odds API cost: historical event odds = 10 credits × markets × regions; tier A ≈ 50 credits a game, B ≈ 60, C ≈ 50; about 1,070 games since May 2023.

## Model (props-1.1, Dec 20 2026)
- Walk-forward projection backtest 2021-2026 beats a 4-game weighted average in all 11 markets (passing 11-14% smaller misses, rushing/receiving 5-9%), PIT calibration within 0.033 everywhere.
- Closing-line backtest (tier A pull: DK/FD/10 other US books, 50 min before kickoff, 1,066 games 2023 to week 15 2026; `edge_analysis.py`): the model adds information beyond the market out of sample in every group but earns only 8-19% of the blend weight. Bets are priced with that logistic blend (`board/settings.json` → `blend`, per group [model coef, market coef, intercept]); "Model influence" on the page scales the model coefficient (1.0 = tested).
- Tested rules (`board/settings.json` → `rules`): rushing-yards UNDER at the better of DK/FD with blended EV 4-10% = tier A (450 bets, +13.2%, t 3.1, positive all 4 seasons); 2-4% = tier B (594 bets, +4.1%, weaker recently). Watch list: receiving-yards and receptions unders at EV 2-10%. Everything else, all overs, anytime TD and any EV above 10% = pass (EV > 10% lost 17.6%).
- Blind at the better of DK/FD: overs lose 8-13%, unders roughly break even (receptions +0.2%, rush yds +1.2%, rec yds -1.6%, pass yds -10.0%).
- Quarter Kelly capped at 1.5% of bankroll; at most 6 bets a game on the board. Yes-only anytime-TD prices: 10% margin assumed when de-vigging.
- Untested: earlier (opening) lines. A tier C pull would test them; the history file stays out of the repo (paid data).
- To refresh settings after new history: history_from_board.py → backtest_edges.py → edge_analysis.py → stress_test.py 300 → perm_matched.py 200 → make_settings.py (writes board/settings.json; `--check` prints the edge rows only), then rerun build_board.py.
- Pressure test (2026-12-20): a look-ahead leak in two league-level priors (features.py, fixed with prior_ratio) inflated tier A from +10.1% to +13.2%. Permutation test: replacing the model's disagreement with the market by shuffled noise of the same size still gives about +7% on the same number of rush-yds unders (p = 0.14), so much of the edge is a market pattern (rush-yds unders win more often than DK/FD prices imply); the model finds about 4.5x as many qualifying bets (p = 0.005 on total units). Under that null the rule search confirms at least one rule 25% of the time. Top 5 players = 40% of tier A profit. Results: out/stress_test.json, out/perm_matched.json.

- PIN / lock: the Pages copy must use the ATS board's lock (gh-pages root `lock.json`, made by setup.html when the PIN is set or reset). board/lock.json is a copy of it; the scheduled refresh copies it from gh-pages before building, so a PIN reset carries over. If the props board says it's locked with the ATS PIN, re-copy the lock and rebuild (2026-12-20: the copy here was stale after the PIN reset).
- Injuries: the build uses the official report for each game's week (no carry-over from earlier weeks): Out/Doubtful are dropped and their usage shared out, Questionable stay in (tagged). It also simulates each game again with each key skill player out (top usage on his team, or on the report; g.scn in data.json). On the board, Refresh injuries pulls ESPN's live list (Sleeper if ESPN fails; cached 30 min, also checked on load): a player listed Out or Doubtful comes off the board and his teammates switch to his scenario (biggest absence only if several); a starting QB out holds that team's bets back. A designation only counts for the team's next game (entries dated after an earlier game's kickoff for later games). Inside Claude outside requests are blocked: use the Pages copy or paste ESPN's list. For a scratch ESPN doesn't have yet: `python pipeline/build_board.py --days 8 --sims 10000 --out "MIA=Ollie Gordon II"` and redeploy (--out applies to every upcoming game of that team).
