"""Pressure tests for the rushing-yards-under edge (run after edge_analysis.py).
  1 permutation test of the whole rule search (does a model with its information scrambled still 'find' rules?)
  2 naive placebo rules (is it the model, or a simple pattern any bettor could see?)
  3 sensitivity slices, player concentration, calibration
  4 bankroll simulation at the board's staking"""
import json, sys
import numpy as np, pandas as pd
from edge_analysis import fit_blend, price, ct, DISC, HOLD, EV_GRID
from common import OUT, PROC
rng = np.random.default_rng(42)
N_PERM = int(sys.argv[1]) if len(sys.argv) > 1 else 60
res = {}
d = pd.read_parquet(OUT / "edge_bets_close_allbooks.parquet")
d = d[d.fair_over_mkt.notna() & d.p_over_model.notna()]


def honest(df):
    parts = []
    for s in DISC:
        parts.append(price(df[df.season == s], fit_blend(df[df.season.isin([x for x in DISC if x != s])])))
    co = fit_blend(df[df.season.isin(DISC)])
    for s in HOLD:
        parts.append(price(df[df.season == s], co))
    return pd.concat(parts)


def search(b):
    """Same rule search as edge_analysis: returns list of confirmed rules and best holdout t among selected."""
    conf, best_t = [], -9
    for mk in b.market_key.unique():
        for side in ("over", "under"):
            x0 = b[(b.market_key == mk) & (b.side == side)]
            for thr in EV_GRID:
                sel = x0[x0.ev >= thr]
                dd, hh = sel[sel.season.isin(DISC)], sel[sel.season.isin(HOLD)]
                if len(dd) < 100:
                    continue
                td = ct(dd)
                if dd.profit.mean() > 0 and td >= 1.5:
                    th = ct(hh) if len(hh) else np.nan
                    best_t = max(best_t, th if th == th else -9)
                    if len(hh) and hh.profit.mean() > 0 and th >= 1.0:
                        conf.append((mk, side, thr))
    return conf, best_t


# ---- 1. permutation test
# Null: the model's DISAGREEMENT with the market (logit model - logit market) carries no information.
# Shuffle that disagreement among props of the same season and market, keep the market price, rerun the whole
# blend fit + rule search. Keeps realistic disagreement sizes, so the search has the same room to overfit.
def lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))
props = d.drop_duplicates(["game_id", "player_id", "market_key", "line"])[["season", "market_key", "game_id", "player_id", "line",
                                                                         "p_over_model", "p_push", "fair_over_mkt"]].reset_index(drop=True)
pc = props.p_over_model / (1 - props.p_push).clip(lower=1e-6)
props["diff"] = lg(pc) - lg(props.fair_over_mkt)
perm_conf, perm_rush = [], []
for i in range(N_PERM):
    pp = props.copy()
    for _, idx in pp.groupby(["season", "market_key"]).indices.items():
        pp.loc[idx, "diff"] = pp.loc[idx, "diff"].to_numpy()[rng.permutation(len(idx))]
    pp["p_over_model"] = (1 / (1 + np.exp(-(lg(pp.fair_over_mkt) + pp["diff"])))) * (1 - pp.p_push)
    dp = d.drop(columns=["p_over_model"]).merge(pp[["game_id", "player_id", "market_key", "line", "p_over_model"]],
                                                on=["game_id", "player_id", "market_key", "line"], how="left")
    hb = honest(dp)
    c, bt = search(hb)
    x = hb[(hb.market_key == "rush_yds") & (hb.side == "under") & (hb.ev >= 0.04) & (hb.ev <= 0.10)]
    perm_conf.append(len(c)); perm_rush.append(float(x.profit.mean()) if len(x) else np.nan)
    print(f"  perm {i + 1}/{N_PERM}: confirmed {len(c)}  rush-under 4-10% roi {perm_rush[-1]:+.3f} n={len(x)}", flush=True)
real_honest = pd.read_parquet(OUT / "edge_bets_honest.parquet")
real_conf, real_best = search(real_honest)
xr = real_honest[(real_honest.market_key == "rush_yds") & (real_honest.side == "under") & (real_honest.ev >= 0.04) & (real_honest.ev <= 0.10)]
real_rush = float(xr.profit.mean())
pr = np.array(perm_rush)
res["permutation"] = dict(n=N_PERM, share_with_any_confirmed=float(np.mean(np.array(perm_conf) > 0)),
                          mean_confirmed=float(np.mean(perm_conf)), real_confirmed=len(real_conf), real_rules=[list(r) for r in real_conf],
                          rush_under_A_real_roi=round(real_rush, 4), rush_under_A_perm_mean=round(float(np.nanmean(pr)), 4),
                          rush_under_A_perm_p95=round(float(np.nanpercentile(pr, 95)), 4),
                          rush_under_A_p_value=round(float((np.sum(pr >= real_rush) + 1) / (np.sum(~np.isnan(pr)) + 1)), 4))
# was the 10% EV cap visible in the discovery seasons alone?
hi = real_honest[real_honest.ev > 0.10]
res["ev_over_10pct_by_period"] = {p: dict(n=int(len(x)), roi=round(float(x.profit.mean()), 4), t=round(float(ct(x)), 2))
                                  for p, x in hi.assign(p=np.where(hi.season.isin(DISC), "2023-24", "2025-26")).groupby("p")}
hr = hi[(hi.market_key == "rush_yds") & (hi.side == "under")]
res["rush_under_ev_over_10pct_by_period"] = {p: dict(n=int(len(x)), roi=round(float(x.profit.mean()), 4))
                                             for p, x in hr.assign(p=np.where(hr.season.isin(DISC), "2023-24", "2025-26")).groupby("p")}
json.dump(res, open(OUT / "stress_test_part1.json", "w"), indent=1, default=str)
# ---- 2. placebos on rushing-yards unders
b = pd.read_parquet(OUT / "edge_bets_honest.parquet")
pg = pd.read_parquet(PROC / "features.parquet", columns=["game_id", "player_id", "p_rushing_yards", "lt_carries", "position", "week", "season_type", "spread", "wind_mph", "indoor", "n_prev_season"])
b = b.merge(pg, on=["game_id", "player_id"], how="left")
ru = b[(b.market_key == "rush_yds") & (b.side == "under")]
A = ru[(ru.ev >= 0.04) & (ru.ev <= 0.10)]
def st(x):
    return dict(n=int(len(x)), roi=round(float(x.profit.mean()), 4) if len(x) else None, t=round(float(ct(x)), 2) if len(x) >= 20 else None,
                hit=round(float((x.profit > 0).sum() / max(1, (x.result != "push").sum())), 3) if len(x) else None)
pl = {}
pl["tier A rule (EV 4-10%)"] = st(A)
pl["every rush-yds under (better of DK/FD)"] = st(ru[ru.line == ru.modal_line])
for k in (5, 10, 15):
    pl[f"naive: line >= recent avg + {k} yds"] = st(ru[(ru.line == ru.modal_line) & (ru.line >= ru.p_rushing_yards + k)])
pl["model alone says under (median < line), no market blend"] = st(ru[(ru.line == ru.modal_line) & (ru.model_median < ru.line)])
pl["model alone says under by 10+ yds"] = st(ru[(ru.line == ru.modal_line) & (ru.model_median <= ru.line - 10)])
pl["under at plus money"] = st(ru[ru.dec >= 2.0])
res["placebo"] = pl
# overlap: how much of tier A is the naive rule?
naive = (A.line >= A.p_rushing_yards + 10)
res["tierA_overlap_with_naive10"] = round(float(naive.mean()), 3)
# ---- 3. sensitivity
sens = {}
A2 = ru[(ru.ev >= 0.02) & (ru.ev <= 0.10)]
for name, grp in [("book", "book"), ("position", "position")]:
    sens[name] = {str(k): st(x) for k, x in A.groupby(grp)}
A = A.assign(phase=pd.cut(A.week, [0, 6, 12, 18, 30], labels=["wk1-6", "wk7-12", "wk13-18", "playoffs"]),
             linebin=pd.cut(A.line, [0, 20, 45, 70, 400], labels=["<20", "20-45", "45-70", "70+"]),
             pricebin=pd.cut(A.dec, [1, 1.77, 1.91, 5], labels=["-130 or worse", "-129 to -110", "better than -110"]),
             fav=np.where(A.spread.abs() < 3, "close game", np.where(A.spread > 0, "team favoured 3+", "team underdog 3+")))
for c in ("phase", "linebin", "pricebin", "fav"):
    sens[c] = {str(k): st(x) for k, x in A.groupby(c, observed=True)}
sens["ev_band"] = {f"{lo:.0%}-{hi:.0%}": st(ru[(ru.ev >= lo) & (ru.ev < hi)]) for lo, hi in [(0, .02), (.02, .04), (.04, .06), (.06, .08), (.08, .10), (.10, 1)]}
# blend scale: re-price with the model coefficient scaled
sc = {}
for scale in (0.5, 1.0, 1.5, 2.0):
    parts = []
    for s in DISC + HOLD:
        co = fit_blend(d[d.season.isin([x for x in DISC if x != s])]) if s in DISC else fit_blend(d[d.season.isin(DISC)])
        co = {g: [a * scale, bb, cc] for g, (a, bb, cc) in co.items()}
        parts.append(price(d[d.season == s], co))
    bb = pd.concat(parts)
    x = bb[(bb.market_key == "rush_yds") & (bb.side == "under") & (bb.ev >= 0.04) & (bb.ev <= 0.10)]
    sc[str(scale)] = st(x)
sens["model_weight_scale"] = sc
# drop the 5 most profitable players
prof = A.groupby("player_id").profit.sum().sort_values(ascending=False)
sens["without_top5_players"] = st(A[~A.player_id.isin(prof.index[:5])])
sens["players"] = dict(unique=int(A.player_id.nunique()), top5_share_of_profit=round(float(prof.iloc[:5].sum() / prof.sum()), 3) if prof.sum() > 0 else None)
res["sensitivity"] = sens
# calibration of the blended under-probability for rushing yards (all EV)
rr = ru[ru.line == ru.modal_line].copy()
rr["pb"] = pd.cut(rr.pw, [0, .45, .5, .55, .6, .65, 1])
res["calibration_rush_under"] = {str(k): dict(n=int(len(x)), pred=round(float(x.pw.mean()), 3), won=round(float(((x.result == "under")).mean()), 3)) for k, x in rr.groupby("pb", observed=True)}
# ---- 4. bankroll simulation (board staking: quarter Kelly, cap 1.5% of bankroll, A and B)
def sim(bets, kf=0.25, cap=0.015, bank0=1000.0):
    bets = bets.sort_values(["season", "week", "game_id"])
    bank, peak, mdd, streak, worst_streak = bank0, bank0, 0.0, 0, 0
    for (s, w), wk in bets.groupby(["season", "week"], sort=False):
        start = bank; pnl = 0.0
        for r in wk.itertuples():
            bdec = r.dec - 1; pw = r.pw; pl = 1 - pw - r.p_push
            k = max(0.0, (bdec * pw - pl) / (bdec * (pw + pl)))
            stake = min(cap * start, kf * k * start)
            pnl += stake * r.profit
            if r.profit < 0: streak += 1; worst_streak = max(worst_streak, streak)
            elif r.profit > 0: streak = 0
        bank += pnl; peak = max(peak, bank); mdd = max(mdd, 1 - bank / peak)
    return dict(final=round(bank, 0), max_drawdown=round(mdd, 3), longest_losing_streak=worst_streak, bets=int(len(bets)))
AB = b[(b.market_key == "rush_yds") & (b.side == "under") & (b.ev >= 0.02) & (b.ev <= 0.10)]
res["bankroll"] = {"tier A only": sim(A), "tier A + B": sim(AB)}
json.dump(res, open(OUT / "stress_test.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
