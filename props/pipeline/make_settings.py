"""Build board/settings.json (blend, tested rules, edge results, stress-test notes) from the backtest outputs.
Run after backtest_edges.py, edge_analysis.py, stress_test.py and perm_matched.py.
  python make_settings.py [--bets out/edge_bets_honest.parquet] [--check]"""
import argparse, json
import numpy as np, pandas as pd
from edge_analysis import ct
from common import OUT, ROOT

RULES = [{"market": "rush_yds", "side": "under", "ev_min": 0.04, "ev_max": 0.10, "tier": "a"},
         {"market": "rush_yds", "side": "under", "ev_min": 0.02, "ev_max": 0.04, "tier": "b"}]
EXPOSURE = {"slate": 0.05, "game": 0.02, "team": 0.02}   # risk layer defaults (fractions of bankroll); see out/exposure_caps.json
WATCH = [{"market": "rec_yds", "side": "under", "ev_min": 0.02, "ev_max": 0.10},
         {"market": "receptions", "side": "under", "ev_min": 0.02, "ev_max": 0.10}]
SOURCE = ("Closing DraftKings/FanDuel lines 50 min before kickoff, 1,066 games 2023 to week 15 of 2026 (tier A pull). "
          "Model-market blend for each season fit without that season; rules chosen on 2023-24 and confirmed on 2025-26.")


def sel(b, r, upper_inclusive):
    m = (b.market_key == r["market"]) & (b.side == r["side"]) & (b.ev >= r["ev_min"])
    return m & ((b.ev <= r["ev_max"]) if upper_inclusive else (b.ev < r["ev_max"]))


def row(label, tier, x):
    return dict(label=label, tier=tier, n=int(len(x)), hit=round(float((x.profit > 0).sum() / max(1, (x.result != "push").sum())), 3),
                roi=round(float(x.profit.mean()), 3), t=round(float(ct(x)), 2),
                by_season={str(int(s)): round(float(g.profit.mean()), 3) for s, g in x.groupby("season")})


def edge_rows(b):
    a = sel(b, RULES[0], True); bb = sel(b, RULES[1], False)
    w1 = sel(b, WATCH[0], True); w2 = sel(b, WATCH[1], True)
    band = (b.ev >= 0.02) & (b.ev <= 0.10)
    return [row("Rushing yards under, EV 4-10%", "A", b[a]), row("Rushing yards under, EV 2-4%", "B", b[bb]),
            row("Receiving yards under, EV 2-10% (watch)", "watch", b[w1]), row("Receptions under, EV 2-10% (watch)", "watch", b[w2]),
            row("Every other side with EV 2-10%", "none", b[band & ~(a | bb | w1 | w2)]), row("Any bet with EV over 10%", "none", b[b.ev > 0.10])]


def stress_text(st, pm, A):
    p = pm["top_roi"]
    tier = A[0]
    return (f"Pressure test: tier A returned {tier['roi']:+.1%} (t {tier['t']}) after a small look-ahead leak in the features was fixed "
            f"(it was +13.2% before). When the model's opinion was swapped for random noise of the same size, the same rule still averaged "
            f"{p['null_mean']:+.1%} on the same number of bets ({pm['n_perm']} shuffles; the real model's edge over them is not statistically "
            f"clear, p = {p['p_value']:.2f}). So much of the return is a market pattern: rushing-yard unders at these books win a bit more often "
            f"than their prices imply. The model's own part shows where it disagrees with the market, and in finding about "
            f"{pm['real']['band_n'] / max(1, pm['null_band_n_median']):.1f}x as many qualifying bets (total units p = {pm['band_units']['p_value']:.3f}). "
            f"{st['sensitivity']['players']['top5_share_of_profit']:.0%} of the profit came from 5 players; without them "
            f"{st['sensitivity']['without_top5_players']['roi']:+.1%} (t {st['sensitivity']['without_top5_players']['t']}). "
            f"Weeks 13-18 were the weakest stretch ({st['sensitivity']['phase']['wk13-18']['roi']:+.1%} on {st['sensitivity']['phase']['wk13-18']['n']} bets). "
            f"Both a weaker and a stronger Model influence did worse than 1.0x. Keep stakes small.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bets", default=str(OUT / "edge_bets_honest.parquet"))
    ap.add_argument("--check", action="store_true", help="print the edge rows only")
    a = ap.parse_args()
    b = pd.read_parquet(a.bets)
    rows = edge_rows(b)
    if a.check:
        for r in rows:
            print(r)
        return
    ea = json.load(open(OUT / "edge_analysis.json"))
    blend = json.load(open(OUT / "board_settings.json"))["blend"]
    st = json.load(open(OUT / "stress_test.json")); pm = json.load(open(OUT / "perm_matched.json"))
    info = [dict(group=i["group"], model_share=round(i["model_share"], 3), gain=round(i["gain"], 4), gain_lo=round(i["gain_lo"], 4),
                 gain_hi=round(i["gain_hi"], 4), n=int(i["n"])) for i in ea["info_holdout"]]
    blind = [dict(market=x["market"], side=x["side"], n=int(x["n"]), roi=round(float(x["roi"]), 3)) for x in ea["blind"]]
    out = {"version": "props-1.2", "blend": {g: [round(v, 4) for v in c] for g, c in blend.items()}, "rules": RULES, "watch": WATCH, "exposure": EXPOSURE,
           "edge": {"source": SOURCE, "rules": rows, "blind": blind, "info": info, "stress": stress_text(st, pm, rows)}}
    json.dump(out, open(ROOT / "board" / "settings.json", "w"), indent=1)
    print(json.dumps(out["edge"]["rules"], indent=0)); print(out["edge"]["stress"])


if __name__ == "__main__":
    main()
