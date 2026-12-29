# CFP ATS Board: pipeline and refresh runbook

## Repo
Code home: github.com/dp9291-sys/nfl-board, branch `cfp-board`, folder `cfp/` (pipeline/, board/, tests/, RUNBOOK.md). If /home/claude/model is gone, add_repo (push) then clone that branch and copy cfp/pipeline/*.py to /home/claude/model, cfp/board/* to /home/claude/board, cfp/tests/* to /home/claude/jstest. After every refresh: copy updated scripts + board files into cfp/, commit (with the session attribution lines) and `git -c push.negotiate=true push`.

Artifact: "CFP ATS Board", slug 25d21faa-6874-4b24-8a28-a2e6410c93c5 (files: index.html, cfp.json, pipeline/*).
Working dirs: /home/claude/data (raw), /home/claude/model (scripts + intermediates), /home/claude/board (published files).

## Live site
The board also runs as a normal website at https://dp9291-sys.github.io/nfl-board/cfp/ (gh-pages branch, folder cfp/: index.html + cfp.json). There, Refresh lines calls The Odds API directly and Refresh weather uses Open-Meteo; inside the Claude artifact both fall back (paste flow / AccuWeather connector). Deploy: branch from origin/gh-pages, copy board/index.html + board/cfp.json into cfp/, push the branch and give the user a compare link to merge into gh-pages (Claude may not push to gh-pages directly).

## Data (all reachable from the workspace; github release downloads work, api.github.com does not)
- Play-by-play: https://github.com/sportsdataverse/sportsdataverse-data/releases/download/cfbfastR_cfb_pbp/play_by_play_{YYYY}.parquet -> data/pbp/pbp_YYYY.parquet (2014-2026)
- Schedules (with postseason + playoff fields): .../releases/download/cfb_schedules/cfb_schedules_{YYYY}.parquet -> data/sch2/s_YYYY.parquet
- ESPN single lines: .../releases/download/espn_cfb_betting/betting_{YYYY}.parquet -> data/betting_YYYY.parquet
- Multi-book lines 2006-2025 (open + close, Pinnacle to 2019): https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main/betting/parquet/cfb_line_odds.parquet
- Talent: .../releases/download/cfb_team_talent/cfb_team_talent_{YYYY}.parquet
- The Odds API is NOT reachable from the shell (and pages can't fetch it): the user pastes the feed into the board.

## Run order
1. prep_games.py   -> model/games.parquet (one row per FBS game, home spread in book form)
2. fix_lines.py    -> drops 132 games where our line and the pbp line disagree by >7
3. prep_pbp.py     -> model/teamgames.parquet (per team-game offense stats, garbage time removed). Re-run for 2026 only if short on time (edit range).
4. ratings.py      -> model/features.parquet + snaps2026.pkl (walk-forward ridge ratings; talent prior on points)
5. analysis.py     -> X.parquet + analysis.json (stats line, 19 signal tests, BH FDR)
6. model2.py       -> done.parquet + model2.json (smooth key-number PMF, walk-forward weights for d_st and postseason rest, tier backtest, CFP context)
7. build_board.py  -> model/cfp_base.json (teams, games, bracket, ratings pairs, pmf, backtest, recap). THE CURRENT ROUND IS HARD-CODED: `QF` (game ids), `info` (tv/city/bowl/next), `fallback` (published lines, home spread in book form; home = better seed as ESPN lists it), `recap` (previous round's results vs the board's picks) and `bracket` (next round's slots, each with `from` = the two feeding game ids). For the next round: swap these for the new games. First-round version kept as build_board_r1.py.
7b. niche.py      -> Z.parquet + niche.json (12 college-only angles; needs data/team_info_YYYY.parquet from releases/download/cfb_team_info/cfb_team_info_{YYYY}.parquet)
7c. angles.py     -> angles.json (walk-forward, shrunk weights for altitude [true home games only], body clock, warm team in the cold)
7d. bt2026.py + summary snippet -> bt2026_summary.json (season replay shown on the board; rerun write_rationale after)
7e. it_learn.py / trend2026.py -> offence-vs-defence and rating-trend tests; trend2026.json (watch indicator, not in projection)
8. write_rationale.py -> board/cfp.json (written handicaps keyed by HOME team, news, sources, lines_asof, LOOK = lookahead section text, RECAP = recap section text, venue sites: neutral games take their bowl's site from SITES)
9. Test: node /home/claude/jstest/qa.js (end-to-end, written for the quarterfinal slate; first-round version qa_r1.js) and test.js / t3.js / t4.js (jsdom harness)
10. Publish: publish_files slug above, mode patch, files index.html + cfp.json, base_version from get_artifact.

## Model (as of Dec 7, 2026)
Projection = market anchor (Pinnacle if posted, else median) + 0.0722 x special-teams gap (net ST EPA/game, home minus away)
             - 0.1328 x rest-day gap (home minus away, clipped +/-21, postseason only)
             + 0.67 x altitude climb (HALF of the fitted 1.341: 2021-25 went only 131-121; 2026 drove the discovery) (km) for visitors to home stadiums >= 1,200 m (non-neutral only)
             + 0.862 x body-clock flag (west team <11:30 body time with venue 2+ h east; east team >=21:30 body time with venue 2+ h west)
             + 2.055 x warm-weather team (home lat < 33.5) at cold outdoor site (lat >= 39, Nov-Jan)
             + user news. Ratings line trust default 0. Venue info: games[].site, bracket[].site (synthetic feed games match a bracket slot by kickoff).
Picks are GRADED AT THE CONSENSUS LINE (median of books, rounded to .5) at -110 by default; anchor defaults to consensus. Best-available-book grading is an option and the best price is shown as a shopping note. Books 2.5+ pts off the median are ignored for shopping; in-game odds are never priced.
Tiers: EV >= 5% A, 3-5% B, else Lean (still the better side). Every game gets a pick. COIN FLIP = Lean with |projection - line at chosen book| < 0.5 (2026 replay: such picks 361-338).
Postseason backtest 2017-2025: A 17 bets 70.6%, B 13 bets 30.8% (A+B 30 bets 53.4%), Lean 307 bets 50.8%.

## Refresh checklist (each round)
- Pull fresh 2026 pbp + schedules + ESPN lines; rerun 1-8.
- New games: search news (injuries, opt-outs, portal, coaching changes, weather for outdoor sites), opening lines across books; write a handicap per game in write_rationale.py (keyed by home team as listed in the schedule file; playoff "home" = better seed).
- Remove finished games from the board's game list or mark results; update bracket.
- Message the user: picks, tiers, what changed.

## Weather button
Page declares mcp: AccuWeather / widgets-daily-claude. games[].site.wx_key and bracket[].site.wx_key hold AccuWeather location keys (Provo 331215, Knoxville 331087, Austin 351193, Miami Gardens 2243453, Pasadena 337195). Wind >= 10 mph trims the total used for the key-number grouping by 1.5 (same as NFL board). New outdoor sites need a wx_key (look up with AccuWeather search).

## Status log
- Dec 16: pre-first-round refresh (Castellanos ruling, BYU flip).
- Dec 20: first round final (board 2-2, all coin flips; CLV 0 net). Quarterfinals added: Miami -1.5 B, Iowa +10.5 A, BYU +17.5 lean, Texas -3.5 B at consensus. All four edges come from the postseason rest term (turn rest off and each is a coin flip); bigger rest gaps (10+ days) covered 7-26 since 2015, 2-12 in 2024-25.
- Dec 29: pre-quarterfinal check. Lines: Miami -1, ND -10, Georgia -17.5, Texas -3.5 (Rose Bowl total 51.5 -> 46.5 on a heavy-rain forecast). Picks unchanged; Texas moves B -> A only because the lower total puts it in the low-total margin table.
