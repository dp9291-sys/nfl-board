"""Summarise the walk-forward projection backtest (2021-2026) into JSON files for the results dashboard."""
import json, pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from eval_proj import load, summary
SRC = pathlib.Path(__file__).read_text()
OUTD = pathlib.Path(__file__).resolve().parents[1] / "out" / "dash"
OUTD.mkdir(parents=True, exist_ok=True)   # out/ is not in git; a fresh clone has no out/dash
LABEL = {"pass_yds": "Passing yards", "pass_att": "Pass attempts", "pass_cmp": "Completions", "pass_tds": "Passing TDs",
         "pass_int": "Interceptions", "rush_yds": "Rushing yards", "rush_att": "Rush attempts", "rec_yds": "Receiving yards",
         "receptions": "Receptions", "anytime_td": "Anytime TD", "kick_pts": "Kicking points"}
d = load()
meta = [{"label": "make_dash_data.py", "value": SRC, "type": "code", "lang": "python"},
        {"label": "Input", "value": "out/proj_backtest_2021..2026.parquet (walk-forward: each season predicted by models fit only on earlier seasons)"}]
s = summary(d).reset_index()
rows = [dict(market=LABEL[r.market], market_key=r.market, n=int(r.n), mae_model=round(r.mae_model, 2), mae_naive=round(r.mae_naive, 2),
             mae_improve_pct=round(100 * (1 - r.mae_model / r.mae_naive), 1), brier_skill=round(r.brier_skill, 3),
             cover80=round(100 * r.cover80, 1), bias=round(r.bias, 2), pit_maxdev=round(r.pit_maxdev, 3)) for r in s.itertuples()]
rows.sort(key=lambda r: -r["n"])
json.dump({"rows": rows, "meta": meta}, open(OUTD / "markets.json", "w"))
x = d.dropna(subset=["p_over_syn"]); o = (x.actual > x.syn_line).astype(float)
b = pd.cut(x.p_over_syn, np.linspace(0, 1, 11), include_lowest=True)
rel = pd.DataFrame({"pred": x.p_over_syn.groupby(b, observed=True).mean(), "obs": o.groupby(b, observed=True).mean(), "n": o.groupby(b, observed=True).size()}).reset_index(drop=True)
json.dump({"rows": [dict(pred=round(r.pred, 3), obs=round(r.obs, 3), n=int(r.n)) for r in rel.itertuples()], "meta": meta}, open(OUTD / "reliability.json", "w"))
srows = []
for season, g in d.groupby("season"):
    ss = summary(g).reset_index()
    for r in ss.itertuples():
        if r.market in ("pass_yds", "rush_yds", "rec_yds", "receptions", "anytime_td"):
            srows.append(dict(season=int(season), market=LABEL[r.market], mae_improve_pct=round(100 * (1 - r.mae_model / r.mae_naive), 1),
                              brier_skill=round(r.brier_skill, 3), n=int(r.n)))
json.dump({"rows": srows, "meta": meta}, open(OUTD / "seasons.json", "w"))
print(len(rows), len(rel), len(srows))
