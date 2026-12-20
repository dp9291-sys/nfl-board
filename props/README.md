# NFL Props Board

Model and page behind the **NFL Props Board** artifact on Claude and its GitHub Pages copy at
https://dp9291-sys.github.io/nfl-board/props/ (player props: passing, rushing, receiving, touchdowns, interceptions, kicking points).

- `pipeline/` — Python: nflverse data download, leak-free features, component models (LightGBM), the Monte Carlo game simulator, walk-forward backtests, the Odds API client, and `build_board.py`, which writes the board's data file.
- `board/` — the page (`index.html`), the line-history plan (`history_plan.json`) and `lock.json` (the NFL Board's public key and PIN-locked private key, the same one the ATS board uses). The weekly data file is not committed here: the Pages copy gets an encrypted `data.json`, the Claude artifact a plain one.
- `tests/` — jsdom checks for both copies of the page (`npm install` in `tests/`, `python tests/make_fixtures.py`, then `node tests/test.mjs`). The fixtures use a throwaway test key with PIN 2468, never the real one.
- `RUNBOOK.md` — run order, weekly refresh checklist, deploy steps.

## Model in one line

Every player's stat line comes from 10,000 simulated games: drives and TD/FG outcomes calibrated to the market's implied team totals → final margin and total → pass/run volume that reacts to that game script → Beta-Binomial usage shares re-split among the players actually active → catch/completion rates and empirical per-play yardage with a game-level efficiency shock → touchdowns allocated by red-zone/TD-share models. Inputs include opponent-adjusted EPA (weekly ridge), pace, pass rate over expectation, defence-vs-position, an EPA-over-replacement WAR proxy, injuries (vacated usage, QB changes, OL/DB/front starters out), weather and rest.

The page prices any posted line from the stored distribution (pushes included), calibrates it, and blends it with the de-vigged consensus of every book on the log-odds scale (weight 0.5 by default, untested until the odds backtest runs).

## Notes

- No secrets live here. The Odds API key is typed into the page and stays in the viewer's browser (`nflats_okey`, shared with the ATS board on the same site).
- Raw data (nflverse) is downloaded by `pipeline/download.py` and is not committed.
