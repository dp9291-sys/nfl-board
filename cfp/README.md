# CFP ATS Board

Model and page behind the **CFP ATS Board** artifact on Claude (College Football Playoff picks against the spread, 2026–27).

- `board/` — the published page (`index.html`) and its data file (`cfp.json`), as of the last refresh.
- `pipeline/` — Python that rebuilds `cfp.json`: data download, opponent-adjusted ratings, signal tests, walk-forward weights, cover-odds tables, written cases.
- `tests/` — jsdom checks for the page (`npm install` in `tests/`, then `node test.js` and `node t3.js`).
- `RUNBOOK.md` — run order, data sources, current model weights and the refresh checklist.

## Model in one line

Projection = market anchor (Pinnacle if posted, else median) + special-teams gap + postseason rest gap + college angles (altitude at half weight, body clock, warm team in the cold) + user news. Every game gets a pick; tiers are A (EV 5%+), B (3–5%), Lean, with COIN FLIP marking leans within half a point of the line.

## Notes

- Scripts use absolute paths under `/home/claude/{data,model,board}`; adjust if running elsewhere.
- Raw data (play-by-play, schedules, lines) is downloaded from sportsdataverse / cfbfastR releases and is not committed.
- No secrets live here. The Odds API key is entered in the page and stays in the viewer's browser.
