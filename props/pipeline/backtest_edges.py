"""Backtest the model against real posted DraftKings/FanDuel prop lines and find consistent edges.

Walk-forward and honest:
  * model probabilities come from season artefacts fit only on earlier seasons
  * the market-blend calibration  p = sigmoid(a*logit(p_model) + b*logit(p_market) + c)  for season S is fit
    only on seasons < S with real lines (first season with lines falls back to model-only Platt scaling
    fit on the synthetic-line projection backtest of earlier seasons)
  * rules are DISCOVERED on 2023-2024 and then CONFIRMED on the 2025-2026 holdout
Outputs: out/edge_bets.parquet (every candidate bet), out/edge_report.json (tables used in the report)
"""
import json
import pickle
import zlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from common import PROC, OUT, MARKETS
from simulate import simulate_game, build_tables
from match_odds import load_history

BET_BOOKS = ["draftkings", "fanduel"]   # where the user bets; every book still feeds the market consensus
DISCOVERY = [2023, 2024]
HOLDOUT = [2025, 2026]
EV_GRID = [0.0, 0.03, 0.06, 0.10]
GROUP = {"pass_yds": "yards", "rush_yds": "yards", "rec_yds": "yards", "receptions": "count", "pass_att": "count",
         "pass_cmp": "count", "rush_att": "count", "pass_tds": "td", "pass_int": "td", "anytime_td": "td", "kick_pts": "count"}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def model_probs(props: pd.DataFrame, n_sims=8000) -> pd.DataFrame:
    """Re-run the simulator for every game with posted props; P(over), P(push) at each exact line
    (computed once per game/player/market/line, then joined to every book's quote)."""
    keys = props[["season", "game_id", "player_id", "market_key", "line"]].drop_duplicates()
    out = []
    for season, ps in keys.groupby("season"):
        art = pickle.load(open(PROC / f"artifacts_{season}.pkl", "rb"))
        tables = build_tables(art["raw_tables"])
        pdf, tdf, kick = art["pdf"], art["tdf"], art["kick"]
        for gid, pg in ps.groupby("game_id"):
            tr = tdf[tdf.game_id == gid]
            if len(tr) != 2 or tr.mu_pass_att.isna().any():
                continue
            sims = simulate_game(tr, pdf[pdf.game_id == gid], kick[kick.game_id == gid], art["disp"], tables, n_sims=n_sims,
                                 seed=zlib.crc32(gid.encode()))
            for r in pg.itertuples(index=False):
                st = sims.get(r.player_id, {}).get(MARKETS[r.market_key][1])
                if st is None:
                    continue
                out.append((gid, r.player_id, r.market_key, r.line, float(np.mean(st > r.line)), float(np.mean(st == r.line)),
                            float(np.median(st)), float(np.mean(st))))
        print(f"  simulated season {season}", flush=True)
    m = pd.DataFrame(out, columns=["game_id", "player_id", "market_key", "line", "p_over_model", "p_push", "model_median", "model_mean"])
    return props.merge(m, on=["game_id", "player_id", "market_key", "line"], how="inner")


def attach_outcomes(props):
    pg = pd.read_parquet(PROC / "player_games.parquet")
    cols = {MARKETS[k][1] for k in MARKETS}
    long = pg[["game_id", "player_id"] + [c for c in cols if c in pg]].melt(["game_id", "player_id"], var_name="stat", value_name="actual")
    props = props.copy(); props["stat"] = props.market_key.map(lambda k: MARKETS[k][1])
    return props.merge(long, on=["game_id", "player_id", "stat"], how="left")


def synthetic_platt(season):
    """Model-only Platt scaling from the projection backtest (synthetic lines) of seasons < season."""
    d = pd.concat([pd.read_parquet(OUT / f"proj_backtest_{s}.parquet") for s in range(2021, season) if (OUT / f"proj_backtest_{s}.parquet").exists()])
    d = d.dropna(subset=["p_over_syn"])
    fits = {}
    for g, x in d.assign(grp=d.market.map(GROUP)).groupby("grp"):
        lr = LogisticRegression(C=10).fit(logit(x.p_over_syn.to_numpy()).reshape(-1, 1), (x.actual > x.syn_line).astype(int))
        fits[g] = ("model", lr)
    return fits


def blend_fits(train: pd.DataFrame):
    fits = {}
    train = train.drop_duplicates(["game_id", "player_id", "market_key", "line"])
    for g, x in train.groupby("grp"):
        x = x[x.result != "push"]
        if len(x) < 300:
            continue
        X = np.column_stack([logit(x.p_over_model), logit(x.fair_over_mkt)])
        lr = LogisticRegression(C=10).fit(X, (x.result == "over").astype(int))
        fits[g] = ("blend", lr)
    return fits


def apply_fits(df, fits):
    p = df.p_over_model.copy()
    for g, (kind, lr) in fits.items():
        m = df.grp == g
        if not m.any():
            continue
        X = logit(df.loc[m, "p_over_model"]).to_numpy().reshape(-1, 1) if kind == "model" else \
            np.column_stack([logit(df.loc[m, "p_over_model"]), logit(df.loc[m, "fair_over_mkt"])])
        p[m] = lr.predict_proba(X)[:, 1]
    # the calibrated number is P(over | no push); convert back to unconditional
    return p * (1 - df.p_push)


def run(which="close"):
    import os
    cache = PROC.parent / "odds" / "history_matched.parquet"
    props = pd.read_parquet(cache) if cache.exists() and not os.environ.get("ODDS_HISTORY") else load_history(os.environ.get("ODDS_HISTORY"))
    props = props[props.which == which].copy()
    # market reference: consensus fair prob at the modal line, else the quoting book's own de-vigged prob
    props["fair_over_mkt"] = np.where(props.line == props.modal_line, props.fair_over_mkt, props.fair_over_book)
    props = props[props.fair_over_mkt.notna()]
    props["season"] = props.game_id.str[:4].astype(int)
    props = model_probs(props)
    props = attach_outcomes(props).dropna(subset=["actual"])
    props["result"] = np.where(props.actual > props.line, "over", np.where(props.actual < props.line, "under", "push"))
    props["grp"] = props.market_key.map(GROUP)
    seasons = sorted(props.season.unique())
    parts = []
    for s in seasons:
        prior = props[props.season < s]
        fits = blend_fits(prior) if len(prior) else {}
        fallback = synthetic_platt(s)
        for g in fallback:
            fits.setdefault(g, fallback[g])
        cur = props[props.season == s].copy()
        cur["p_over"] = apply_fits(cur, fits)
        parts.append(cur)
    df = pd.concat(parts)
    df["p_under"] = 1 - df.p_over - df.p_push
    df["ev_over"] = df.p_over * (df.dec_over - 1) - df.p_under
    df["ev_under"] = df.p_under * (df.dec_under - 1) - df.p_over
    df["side"] = np.where(df.ev_over.fillna(-9) >= df.ev_under.fillna(-9), "over", "under")
    df["ev"] = np.where(df.side == "over", df.ev_over, df.ev_under)
    df["dec"] = np.where(df.side == "over", df.dec_over, df.dec_under)
    df["edge_vs_mkt"] = np.where(df.side == "over", df.p_over - df.fair_over_mkt * (1 - df.p_push),
                                 df.p_under - (1 - df.fair_over_mkt) * (1 - df.p_push))
    df["profit"] = np.where(df.result == "push", 0.0, np.where(df.result == df.side, df.dec - 1, -1.0))
    df = df[df.dec.notna() & df.ev.notna()]
    df.to_parquet(OUT / f"edge_bets_{which}_allbooks.parquet")
    df = df[df.book.isin(BET_BOOKS)]
    df.to_parquet(OUT / f"edge_bets_{which}.parquet")
    return df


def cluster_t(x: pd.DataFrame):
    """ROI t-stat with game-clustered standard errors (props in one game are correlated)."""
    g = x.groupby("game_id").profit.agg(["sum", "size"])
    n = g["size"].sum()
    if n < 2 or len(g) < 2:
        return np.nan
    roi = g["sum"].sum() / n
    resid = g["sum"] - roi * g["size"]
    se = np.sqrt((resid ** 2).sum()) / n
    return float(roi / se) if se > 0 else np.nan


def segment_table(df, by):
    rows = []
    for k, x in df.groupby(by):
        rows.append(dict(zip(by if isinstance(by, list) else [by], k if isinstance(k, tuple) else (k,)),
                         n=len(x), hit=(x.profit > 0).sum() / max(1, (x.result != "push").sum()), roi=x.profit.mean(), t=cluster_t(x),
                         avg_ev=x.ev.mean(), units=x.profit.sum()))
    return pd.DataFrame(rows)


def discover_and_confirm(df):
    """Pick rules on DISCOVERY seasons, report them untouched on HOLDOUT."""
    best = df.sort_values("ev", ascending=False).drop_duplicates(["game_id", "player_id", "market_key", "line", "side"])  # best book per bet
    cands = []
    for mk in best.market_key.unique():
        for side in ("over", "under"):
            for thr in EV_GRID:
                cands.append((mk, side, thr))
    rows = []
    for mk, side, thr in cands:
        sel = best[(best.market_key == mk) & (best.side == side) & (best.ev >= thr)]
        d, h = sel[sel.season.isin(DISCOVERY)], sel[sel.season.isin(HOLDOUT)]
        if len(d) < 60:
            continue
        rows.append(dict(market=mk, side=side, ev_min=thr, n_disc=len(d), roi_disc=d.profit.mean(), t_disc=cluster_t(d),
                         n_hold=len(h), roi_hold=h.profit.mean() if len(h) else np.nan, t_hold=cluster_t(h) if len(h) > 1 else np.nan,
                         seasons_pos=int(sum(sel[sel.season == s].profit.mean() > 0 for s in sel.season.unique())),
                         seasons=int(sel.season.nunique())))
    r = pd.DataFrame(rows)
    if r.empty:
        return r
    r["selected"] = (r.roi_disc > 0) & (r.t_disc > 1.5)
    r["confirmed"] = r.selected & (r.roi_hold > 0) & (r.t_hold > 1.0)
    return r.sort_values(["confirmed", "selected", "t_disc"], ascending=False)


def market_information_test(df):
    """Does the model add information beyond the de-vigged market? Logistic regression of the outcome on
    logit(model) and logit(market), per market group. A positive, significant model weight = real signal."""
    rows = []
    x = df[df.result != "push"].drop_duplicates(["game_id", "player_id", "market_key", "line"])
    for g, d in x.groupby("grp"):
        if len(d) < 300:
            continue
        X = np.column_stack([logit(d.p_over_model), logit(d.fair_over_mkt)])
        y = (d.result == "over").astype(int).to_numpy()
        lr = LogisticRegression(C=1e6).fit(X, y)
        p = lr.predict_proba(X)[:, 1]
        W = p * (1 - p)
        Xc = np.column_stack([np.ones(len(d)), X])
        cov = np.linalg.pinv((Xc * W[:, None]).T @ Xc)
        se = np.sqrt(np.diag(cov))
        rows.append(dict(group=g, n=len(d), w_model=lr.coef_[0][0], se_model=se[1], w_market=lr.coef_[0][1], se_market=se[2]))
    return pd.DataFrame(rows)


def clv(open_df, close_df):
    """For bets the model would place at the OPEN snapshot: value of the open price measured at the closing fair price."""
    k = ["game_id", "player_id", "market_key", "line", "book"]
    c = close_df[k + ["fair_over_mkt", "p_push"]].rename(columns={"fair_over_mkt": "fair_close", "p_push": "pp_close"})
    o = open_df.merge(c, on=k, how="inner")
    p_side_close = np.where(o.side == "over", o.fair_close, 1 - o.fair_close)
    o["clv"] = p_side_close * o.dec - 1
    return o


def main():
    close = run("close")
    rep = {}
    for thr in EV_GRID:
        sel = close[close.ev >= thr]
        rep[f"by_season_ev{thr}"] = segment_table(sel, "season").to_dict("records")
        rep[f"by_market_side_ev{thr}"] = segment_table(sel, ["market_key", "side"]).to_dict("records")
    rep["by_book_ev0.03"] = segment_table(close[close.ev >= 0.03], "book").to_dict("records")
    rep["rules"] = discover_and_confirm(close).to_dict("records")
    # which situations drive the edge? (bets with EV >= 3%)
    f = pd.read_parquet(PROC / "features.parquet", columns=["game_id", "player_id", "vac_tgt_share", "vac_carry_share", "qb_changed",
                                                            "wind_mph", "spread", "status_q", "n_prev_season", "team_changed"])
    b = close[close.ev >= 0.03].merge(f, on=["game_id", "player_id"], how="left")
    b["driver"] = np.select(
        [b.vac_tgt_share.fillna(0) + b.vac_carry_share.fillna(0) >= 0.25, b.qb_changed == 1, b.wind_mph.fillna(0) >= 15,
         b.spread.abs() >= 7, b.status_q == 1, (b.n_prev_season < 3) | (b.team_changed == 1)],
        ["teammate_out", "qb_change", "wind_15mph+", "spread_7+", "player_questionable", "early_season_or_new_team"], "baseline")
    rep["drivers_ev0.03"] = segment_table(b, ["driver", "side"]).to_dict("records")
    b["skew_gap"] = np.where(b.market_key.isin(["rec_yds", "rush_yds", "pass_yds"]), (b.model_mean - b.model_median) / b.line.clip(lower=1), np.nan)
    rep["skew_ev0.03"] = segment_table(b.dropna(subset=["skew_gap"]).assign(skew_q=lambda x: pd.qcut(x.skew_gap, 4, labels=False, duplicates="drop")), ["skew_q", "side"]).to_dict("records")
    rep["info_test"] = market_information_test(close).to_dict("records")
    try:
        op = run("open")
        o = clv(op[op.ev >= 0.03], close)
        rep["clv_open_ev0.03"] = segment_table(o.assign(profit=o.clv), ["market_key", "side"]).rename(columns={"roi": "avg_clv"}).to_dict("records")
    except Exception as e:  # open snapshots not pulled
        rep["clv_open_ev0.03"] = f"not available: {e}"
    json.dump(rep, open(OUT / "edge_report.json", "w"), indent=1, default=float)
    rules = [r for r in rep["rules"] if r.get("confirmed")]
    json.dump(rules, open(OUT / "edge_rules.json", "w"), indent=1, default=float)
    fits = blend_fits(close)                       # all seasons with real lines, for live use
    for g, f in synthetic_platt(max(close.season) + 1).items():
        fits.setdefault(g, f)
    pickle.dump(fits, open(OUT / "calibration.pkl", "wb"))
    print(f"{len(rules)} confirmed rules saved to out/edge_rules.json; calibration saved to out/calibration.pkl")
    print(pd.DataFrame(rep["rules"]).head(25).round(3).to_string())
    print(pd.DataFrame(rep["info_test"]).round(3).to_string())


if __name__ == "__main__":
    main()
