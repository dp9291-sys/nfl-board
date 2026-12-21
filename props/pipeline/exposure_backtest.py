"""Backtest the board's exposure caps (risk layer) on the tested tier A/B bets.
Bets are replayed slate by slate (a slate = one US/Eastern calendar day). Within a slate they're ranked by EV and staked
like the board: Kelly fraction of full Kelly, capped at 1.5% of the bankroll at the start of the slate, then trimmed to
the room left under the slate / game / team caps. Reports ROI, final bankroll, maximum drawdown, worst slate, worst
week, volatility and the share of the uncapped expected profit each setting keeps.
  python exposure_backtest.py [--kelly 0.25]  -> out/exposure_caps.json"""
import argparse, json
import numpy as np, pandas as pd
from common import OUT, PROC

TIERS = [("rush_yds", "under", 0.04, 0.10, True), ("rush_yds", "under", 0.02, 0.04, False)]   # (market, side, lo, hi, hi inclusive)
CONFIGS = {"no caps": (None, None, None), "slate 7%": (0.07, 0.02, 0.02), "slate 5% (default)": (0.05, 0.02, 0.02),
           "slate 3%": (0.03, 0.02, 0.02)}


def tier_bets():
    b = pd.read_parquet(OUT / "edge_bets_honest.parquet")
    keep = np.zeros(len(b), bool)
    for mk, side, lo, hi, inc in TIERS:
        keep |= (b.market_key == mk) & (b.side == side) & (b.ev >= lo) & ((b.ev <= hi) if inc else (b.ev < hi))
    b = b[keep].copy()
    f = pd.read_parquet(PROC / "features.parquet", columns=["game_id", "player_id", "team", "kickoff", "week"]).drop_duplicates(["game_id", "player_id"])
    b = b.merge(f, on=["game_id", "player_id"], how="left")
    b["slate"] = pd.to_datetime(b.kickoff).dt.date.astype(str)   # nflverse kickoff is US/Eastern local time
    b["wk"] = b.season.astype(str) + "-" + b.week.astype(str).str.zfill(2)
    pp = b.p_push.fillna(0) if "p_push" in b else 0.0
    b["pl"] = (1 - b.pw - pp).clip(lower=1e-6)
    return b.sort_values(["slate", "ev"], ascending=[True, False])


def run(b, caps, kf):
    cs, cg, ct = caps
    bank, peak, mdd, rows, staked, exp_profit = 1000.0, 1000.0, 0.0, [], 0.0, 0.0
    for sl, x in b.groupby("slate", sort=True):
        start = bank; used_g, used_t, used_s, pnl = {}, {}, 0.0, 0.0
        for r in x.itertuples(index=False):
            bb = r.dec - 1
            k = max(0.0, (bb * r.pw - r.pl) / (bb * (r.pw + r.pl)))
            s = min(start * 0.015, start * kf * k)
            if cs is not None:
                s = max(0.0, min(s, start * cs - used_s, start * cg - used_g.get(r.game_id, 0.0), start * ct - used_t.get(r.team, 0.0)))
            if s < 1:
                continue
            used_s += s; used_g[r.game_id] = used_g.get(r.game_id, 0.0) + s; used_t[r.team] = used_t.get(r.team, 0.0) + s
            pnl += s * r.profit; staked += s; exp_profit += s * r.ev
        bank += pnl; peak = max(peak, bank); mdd = max(mdd, 1 - bank / peak)
        rows.append(dict(slate=sl, wk=x.wk.iloc[0], ret=pnl / start, pnl=pnl, start=start, exposure=used_s / start))
    R = pd.DataFrame(rows)
    wk = R.groupby("wk").agg(pnl=("pnl", "sum"), start=("start", "first"))
    return {"final_bankroll": round(bank, 0), "roi_on_staked": round((bank - 1000) / staked, 4) if staked else 0.0,
            "total_staked": round(staked, 0), "max_drawdown": round(mdd, 4), "worst_slate": round(float(R.ret.min()), 4),
            "worst_week": round(float((wk.pnl / wk.start).min()), 4), "slate_volatility": round(float(R.ret.std()), 4),
            "avg_slate_exposure": round(float(R.exposure.mean()), 4), "max_slate_exposure": round(float(R.exposure.max()), 4),
            "expected_profit": round(exp_profit, 0)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kelly", type=float, default=0.25); a = ap.parse_args()
    b = tier_bets()
    res = {name: run(b, caps, a.kelly) for name, caps in CONFIGS.items()}
    base = res["no caps"]["expected_profit"] or 1.0
    for v in res.values():
        v["ev_captured"] = round(v["expected_profit"] / base, 3)
    out = {"bets": int(len(b)), "slates": int(b.slate.nunique()), "kelly_fraction": a.kelly, "results": res,
           "note": "In-sample for the rule itself (tier A/B were chosen on 2023-24 and confirmed on 2025-26); compare settings with each other, not as a forecast."}
    json.dump(out, open(OUT / "exposure_caps.json", "w"), indent=1)
    print(f"{len(b)} tier A/B bets on {b.slate.nunique()} slates, Kelly fraction {a.kelly}")
    print(f"{'setting':20s} {'final':>7s} {'ROI':>6s} {'staked':>7s} {'max DD':>7s} {'worst slate':>11s} {'worst week':>10s} {'vol':>6s} {'EV kept':>7s}")
    for k, v in res.items():
        print(f"{k:20s} {v['final_bankroll']:7.0f} {v['roi_on_staked']:+6.1%} {v['total_staked']:7.0f} {v['max_drawdown']:7.1%} {v['worst_slate']:+11.1%} "
              f"{v['worst_week']:+10.1%} {v['slate_volatility']:6.1%} {v['ev_captured']:7.0%}")


if __name__ == "__main__":
    main()
