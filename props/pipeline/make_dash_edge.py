"""Closing-line backtest results for the dashboard: tested rules and blind baselines (from board/settings.json)."""
import json, pathlib
SRC = pathlib.Path(__file__).read_text()
ROOT = pathlib.Path(__file__).resolve().parents[1]
st = json.load(open(ROOT / "board" / "settings.json"))
meta = [{"label": "make_dash_edge.py", "value": SRC, "type": "code", "lang": "python"},
        {"label": "Input", "value": "board/settings.json from edge_analysis.py: DraftKings/FanDuel closing lines, 1,066 games 2023 to week 15 of 2026"}]
rows = []
for r in st["edge"]["rules"]:
    bs = r["by_season"]
    rows.append(dict(bets=r["label"], tier=r["tier"], n=r["n"], win_pct=round(100 * r["hit"], 1), roi_pct=round(100 * r["roi"], 1), t=r["t"],
                     s2023=round(100 * bs.get("2023", bs.get(2023, 0)), 1), s2024=round(100 * bs.get("2024", bs.get(2024, 0)), 1),
                     s2025=round(100 * bs.get("2025", bs.get(2025, 0)), 1), s2026=round(100 * bs.get("2026", bs.get(2026, 0)), 1)))
out = ROOT / "out" / "dash"
out.mkdir(parents=True, exist_ok=True)
json.dump({"rows": rows, "meta": meta}, open(out / "edge.json", "w"))
LABEL = {"pass_yds": "Passing yards", "rush_yds": "Rushing yards", "rec_yds": "Receiving yards", "receptions": "Receptions", "anytime_td": "Anytime TD"}
blind = [dict(market=LABEL[b["market"]], side=b["side"], n=b["n"], roi_pct=round(100 * b["roi"], 1)) for b in st["edge"]["blind"]]
json.dump({"rows": blind, "meta": meta}, open(out / "blind.json", "w"))
print(len(rows), len(blind))
