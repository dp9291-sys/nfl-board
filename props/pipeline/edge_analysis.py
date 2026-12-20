"""Edge analysis on real closing lines, with an honest split:
  * blend (model + market) coefficients for 2023 are fit on 2024 and vice versa (cross-fit inside the discovery period)
  * 2025-2026 holdout uses coefficients fit on 2023-2024 only, and rules chosen on 2023-2024 only
  * out-of-sample information test: does adding the model to the market improve holdout log loss?
Reads out/edge_bets_close_allbooks.parquet (written by backtest_edges.py). Writes out/edge_analysis.json and
out/board_settings.json (the tested settings the board uses)."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from common import OUT

BET_BOOKS = ["draftkings", "fanduel"]
DISC, HOLD = [2023, 2024], [2025, 2026]
EV_GRID = [0.0, 0.02, 0.04, 0.06, 0.08]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_rows(df):
    x = df[(df.line == df.modal_line) & (df.result != "push")].drop_duplicates(["game_id", "player_id", "market_key", "line"])
    return x


def fit_blend(df):
    out = {}
    for g, x in fit_rows(df).groupby("grp"):
        pc = x.p_over_model / (1 - x.p_push).clip(lower=1e-6)
        X = np.column_stack([logit(pc), logit(x.fair_over_mkt)])
        lr = LogisticRegression(C=1e4).fit(X, (x.result == "over").astype(int))
        out[g] = [float(lr.coef_[0][0]), float(lr.coef_[0][1]), float(lr.intercept_[0])]
    return out


def apply(df, coefs, scale=1.0):
    p = pd.Series(np.nan, index=df.index)
    for g, (a, b, c) in coefs.items():
        m = df.grp == g
        pc = df.loc[m, "p_over_model"] / (1 - df.loc[m, "p_push"]).clip(lower=1e-6)
        p[m] = 1 / (1 + np.exp(-(scale * a * logit(pc) + b * logit(df.loc[m, "fair_over_mkt"]) + c)))
    return p * (1 - df.p_push)


def price(df, coefs):
    df = df.copy()
    df["p_over"] = apply(df, coefs)
    df["p_under"] = 1 - df.p_over - df.p_push
    df["ev_over"] = df.p_over * (df.dec_over - 1) - df.p_under
    df["ev_under"] = df.p_under * (df.dec_under - 1) - df.p_over
    rows = []
    for side in ("over", "under"):
        x = df[df[f"dec_{side}"].notna()].copy()
        x["side"] = side; x["ev"] = x[f"ev_{side}"]; x["dec"] = x[f"dec_{side}"]
        x["pw"] = x.p_over if side == "over" else x.p_under
        x["profit"] = np.where(x.result == "push", 0.0, np.where(x.result == side, x.dec - 1, -1.0))
        rows.append(x)
    b = pd.concat(rows)
    # one bet per prop and side: the better of the user's books
    b = b[b.book.isin(BET_BOOKS)].sort_values("ev", ascending=False).drop_duplicates(["game_id", "player_id", "market_key", "side"])
    return b


def ct(x):
    g = x.groupby("game_id").profit.agg(["sum", "size"])
    n = g["size"].sum()
    if n < 20 or len(g) < 5:
        return np.nan
    roi = g["sum"].sum() / n
    se = np.sqrt(((g["sum"] - roi * g["size"]) ** 2).sum()) / n
    return float(roi / se) if se > 0 else np.nan


def logloss(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main():
    d = pd.read_parquet(OUT / "edge_bets_close_allbooks.parquet")
    d = d[d.fair_over_mkt.notna() & d.p_over_model.notna()]
    rep = {}
    # ---- out-of-sample information test (holdout log loss: market alone vs market + model)
    co_disc = fit_blend(d[d.season.isin(DISC)])
    h = fit_rows(d[d.season.isin(HOLD)])
    info = []
    for g, x in h.groupby("grp"):
        y = (x.result == "over").astype(int).to_numpy()
        pm = x.fair_over_mkt.to_numpy()
        a, b, c = co_disc[g]
        pc = (x.p_over_model / (1 - x.p_push).clip(lower=1e-6)).to_numpy()
        pb = 1 / (1 + np.exp(-(a * logit(pc) + b * logit(pm) + c)))
        # market-only recalibrated on discovery (fair, so the comparison isolates the model's contribution)
        xm = fit_rows(d[d.season.isin(DISC) & (d.grp == g)])
        lm = LogisticRegression(C=1e4).fit(logit(xm.fair_over_mkt.to_numpy()).reshape(-1, 1), (xm.result == "over").astype(int))
        pmc = lm.predict_proba(logit(pm).reshape(-1, 1))[:, 1]
        # bootstrap by game for the log-loss gain
        gid = x.game_id.to_numpy(); ug = np.unique(gid); rng = np.random.default_rng(0)
        idx = {u: np.nonzero(gid == u)[0] for u in ug}
        gains = []
        for _ in range(300):
            s = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
            gains.append(logloss(y[s], pmc[s]) - logloss(y[s], pb[s]))
        info.append(dict(group=g, n=len(x), w_model=a, w_market=b, model_share=a / (a + b),
                         ll_market=logloss(y, pmc), ll_blend=logloss(y, pb), gain=logloss(y, pmc) - logloss(y, pb),
                         gain_lo=float(np.percentile(gains, 5)), gain_hi=float(np.percentile(gains, 95)),
                         brier_market=float(np.mean((pmc - y) ** 2)), brier_blend=float(np.mean((pb - y) ** 2))))
    rep["info_holdout"] = info
    # ---- priced bets with honest coefficients
    parts = []
    for s in DISC:
        other = [x for x in DISC if x != s]
        parts.append(price(d[d.season == s], fit_blend(d[d.season.isin(other)])))
    for s in HOLD:
        parts.append(price(d[d.season == s], co_disc))
    bets = pd.concat(parts)
    bets.to_parquet(OUT / "edge_bets_honest.parquet")
    # ---- blind baselines (every over / every under at the consensus line, better of DK/FD)
    base = []
    for (mk, side), x in bets[bets.line == bets.modal_line].groupby(["market_key", "side"]):
        base.append(dict(market=mk, side=side, n=len(x), roi=x.profit.mean(), t=ct(x)))
    rep["blind"] = base
    # ---- rule discovery on 2023-24, confirmation on 2025-26
    rules = []
    for mk in sorted(bets.market_key.unique()):
        for side in ("over", "under"):
            for thr in EV_GRID:
                sel = bets[(bets.market_key == mk) & (bets.side == side) & (bets.ev >= thr)]
                dd, hh = sel[sel.season.isin(DISC)], sel[sel.season.isin(HOLD)]
                if len(dd) < 100:
                    continue
                by = {int(s): float(x.profit.mean()) for s, x in sel.groupby("season")}
                rules.append(dict(market=mk, side=side, ev_min=thr, n_disc=len(dd), roi_disc=dd.profit.mean(), t_disc=ct(dd),
                                  n_hold=len(hh), roi_hold=hh.profit.mean() if len(hh) else np.nan, t_hold=ct(hh),
                                  by_season=by, avg_ev=sel.ev.mean()))
    r = pd.DataFrame(rules)
    r["selected"] = (r.roi_disc > 0) & (r.t_disc >= 1.5)
    r["confirmed"] = r.selected & (r.roi_hold > 0) & (r.t_hold >= 1.0)
    rep["rules"] = r.sort_values(["confirmed", "selected", "t_disc"], ascending=False).to_dict("records")
    # ---- EV buckets (all markets, honest coefficients)
    bets["evb"] = pd.cut(bets.ev, [-1, 0, 0.02, 0.04, 0.06, 0.1, 1])
    eb = []
    for (per, b), x in bets.assign(per=np.where(bets.season.isin(DISC), "2023-24", "2025-26")).groupby(["per", "evb"], observed=True):
        eb.append(dict(period=per, ev_bucket=str(b), n=len(x), roi=x.profit.mean(), t=ct(x), hit=float((x.profit > 0).mean())))
    rep["ev_buckets"] = eb
    # ---- by market & side at EV >= 2% by period
    ms = []
    for (per, mk, side), x in bets[bets.ev >= 0.02].assign(per=np.where(bets[bets.ev >= 0.02].season.isin(DISC), "2023-24", "2025-26")).groupby(["per", "market_key", "side"]):
        ms.append(dict(period=per, market=mk, side=side, n=len(x), roi=x.profit.mean(), t=ct(x)))
    rep["market_side_ev2"] = ms
    json.dump(rep, open(OUT / "edge_analysis.json", "w"), indent=1, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else float(o) if isinstance(o, (np.floating, float)) else str(o))
    # ---- settings for the board: blend fit on ALL seasons with lines
    co_all = fit_blend(d)
    conf = [x for x in rep["rules"] if x["confirmed"]]
    json.dump({"blend": co_all, "rules": [dict(market=x["market"], side=x["side"], ev_min=x["ev_min"]) for x in conf]},
              open(OUT / "board_settings.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(info).round(4).to_string(index=False))
    print(pd.DataFrame(base).round(3).to_string(index=False))
    print(r.drop(columns=["by_season"]).sort_values("t_disc", ascending=False).head(20).round(3).to_string(index=False))
    print(pd.DataFrame(eb).round(3).to_string(index=False))
    print("blend all seasons:", {k: [round(v, 3) for v in vv] for k, vv in co_all.items()})


if __name__ == "__main__":
    main()
