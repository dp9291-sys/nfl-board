"""Matched-size permutation test for the rushing-yards-under edge.
Null: the model's disagreement with the market (logit model - logit market) carries no information.
Shuffle it within season x market, refit the honest blend, then compare the real model with the null on
  - ROI of the N best rush-yds unders by EV (EV <= 10%), N = size of the real tier A set
  - total units won in the tier A band (EV 4-10%)
  - ROI of the top third of rush-yds unders by model lean among EV 0-10% bets"""
import json, sys
import numpy as np, pandas as pd
from edge_analysis import fit_blend, price, DISC, HOLD
from common import OUT

rng = np.random.default_rng(7)
N_PERM = int(sys.argv[1]) if len(sys.argv) > 1 else 200
d = pd.read_parquet(OUT / "edge_bets_close_allbooks.parquet")
d = d[d.fair_over_mkt.notna() & d.p_over_model.notna()]


def lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def honest(df):
    parts = [price(df[df.season == s], fit_blend(df[df.season.isin([x for x in DISC if x != s])])) for s in DISC]
    co = fit_blend(df[df.season.isin(DISC)])
    return pd.concat(parts + [price(df[df.season == s], co) for s in HOLD])


def stats(b, n_match):
    ru = b[(b.market_key == "rush_yds") & (b.side == "under") & (b.ev <= 0.10)]
    top = ru.sort_values("ev", ascending=False).head(n_match)
    band = ru[ru.ev >= 0.04]
    return dict(top_roi=float(top.profit.mean()), band_units=float(band.profit.sum()), band_n=int(len(band)),
                hold_top_roi=float(top[top.season.isin(HOLD)].profit.mean()))


real = pd.read_parquet(OUT / "edge_bets_honest.parquet")
n_match = int(((real.market_key == "rush_yds") & (real.side == "under") & (real.ev >= 0.04) & (real.ev <= 0.10)).sum())
R = stats(real, n_match)
props = d.drop_duplicates(["game_id", "player_id", "market_key", "line"])[["season", "market_key", "game_id", "player_id", "line",
                                                                         "p_over_model", "p_push", "fair_over_mkt"]].reset_index(drop=True)
props["diff"] = lg(props.p_over_model / (1 - props.p_push).clip(lower=1e-6)) - lg(props.fair_over_mkt)
groups = props.groupby(["season", "market_key"]).indices
P = []
for i in range(N_PERM):
    pp = props.copy()
    for _, idx in groups.items():
        pp.loc[idx, "diff"] = pp.loc[idx, "diff"].to_numpy()[rng.permutation(len(idx))]
    pp["p_over_model"] = (1 / (1 + np.exp(-(lg(pp.fair_over_mkt) + pp["diff"])))) * (1 - pp.p_push)
    dp = d.drop(columns=["p_over_model"]).merge(pp[["game_id", "player_id", "market_key", "line", "p_over_model"]],
                                                on=["game_id", "player_id", "market_key", "line"], how="left")
    P.append(stats(honest(dp), n_match))
    if (i + 1) % 20 == 0:
        print(f"perm {i + 1}/{N_PERM}", flush=True)
P = pd.DataFrame(P)
out = dict(n_perm=N_PERM, n_match=n_match, real=R)
for k in ("top_roi", "band_units", "hold_top_roi"):
    out[k] = dict(real=round(R[k], 4), null_mean=round(float(P[k].mean()), 4), null_p95=round(float(P[k].quantile(.95)), 4),
                  p_value=round(float(((P[k] >= R[k]).sum() + 1) / (len(P) + 1)), 4))
out["null_band_n_median"] = float(P.band_n.median())
json.dump(out, open(OUT / "perm_matched.json", "w"), indent=1)
print(json.dumps(out, indent=1))
