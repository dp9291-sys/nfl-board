"""Dedicated anytime-TD model: P(player scores 1+ rushing or receiving TD).

A LightGBM classifier on top of the game simulator: its inputs are the simulator's own chance (which carries team scoring
from the market's implied total, opponent-adjusted EPA and game script), plus the player's touchdown opportunity and
efficiency history (tdfeat.py), his role shares, team red-zone finishing and the opponent's red-zone defense.
Trained only on earlier games (walk-forward); the simulator chance used in training is the walk-forward backtest's, so no
training row sees its own game.

  python pipeline/td_model.py eval     walk-forward test 2023-2026 vs the calibrated simulator (and the books, if the
                                       edge backtest's bets file is given with --bets)
"""
import argparse, glob, json, sys
import numpy as np
import pandas as pd
from common import PROC, OUT

FEATS = ["lp_sim", "xtd_pg", "td_oe_pg", "i5_share", "i10_share", "n_rz_tgt_share", "n_gl_carry_share", "n_ez_tgt_share",
         "n_tgt_share", "n_carry_share", "p_snap_pct", "e_rec_td_rate", "e_rush_td_rate", "itt", "opp_def_rz_td_rate",
         "tm_rz_td_rate", "ngs_ryoe_pa", "ngs_yacoe", "pfr_btk_pt", "pos_code", "status_q", "n_prev_season"]
POS = {"QB": 0, "RB": 1, "FB": 1, "WR": 2, "TE": 3}
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, n_estimators=500, verbose=-1)
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
ll = lambda p, y: float(-np.mean(y * np.log(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - y) * np.log(1 - np.clip(p, 1e-4, 1 - 1e-4))))


def _prep(x):
    x = x.copy()
    x["pos_code"] = x.position.map(POS)
    for c in FEATS:
        if c not in x:
            x[c] = np.nan
    return x


def history():
    """Walk-forward backtest rows (simulator chance for each completed player-game) joined to the features."""
    fs = sorted(glob.glob(str(OUT / "proj_backtest_*.parquet")))
    P = pd.concat([pd.read_parquet(f, columns=["game_id", "player_id", "season", "week", "market", "position", "mean", "actual"]) for f in fs])
    P = P[(P.market == "anytime_td") & P.actual.notna()].drop(columns="market").rename(columns={"mean": "p_sim"})
    F = pd.read_parquet(PROC / "features.parquet")
    keep = ["game_id", "player_id"] + [c for c in FEATS if c in F.columns and c not in ("lp_sim", "pos_code")]
    H = P.merge(F[keep], on=["game_id", "player_id"], how="left")
    H["lp_sim"] = lg(H.p_sim); H["y"] = (H.actual > 0).astype(float)
    return _prep(H).reset_index(drop=True)


def fit(H):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(**PARAMS); m.fit(H[FEATS], H.y)
    return m


def predict(m, X):
    return m.predict_proba(_prep(X)[FEATS])[:, 1]


def live(feat_upcoming, p_sim):
    """Fit on every completed backtest row and predict the upcoming players. feat_upcoming: features rows for the
    upcoming games (index aligned with p_sim, the simulator's raw chance)."""
    H = history()
    if len(H) < 5000:
        return None, {}
    m = fit(H)
    X = feat_upcoming.copy(); X["lp_sim"] = lg(np.asarray(p_sim, dtype=float))
    imp = sorted(zip(FEATS, m.booster_.feature_importance("gain")), key=lambda t: -t[1])
    return predict(m, X), {"rows": int(len(H)), "importance": [[f, round(float(v), 1)] for f, v in imp[:10]]}


def evaluate(bets=None, seasons=range(2023, 2027)):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import roc_auc_score
    H = history(); H["pos"] = H.position.replace({"FB": "RB"}); H["p_cal"] = np.nan; H["p_td"] = np.nan
    for s in seasons:
        tr, te = H[H.season < s], H.season == s
        for pos, x in H[te].groupby("pos"):
            f = tr[tr.pos == pos]
            H.loc[x.index, "p_cal"] = IsotonicRegression(out_of_bounds="clip", y_min=.005, y_max=.95).fit(f.p_sim, f.y).predict(x.p_sim)
        H.loc[te, "p_td"] = predict(fit(tr), H[te])
    E = H[H.season.isin(list(seasons))]
    out = {"rows": int(len(E))}
    print(f"walk-forward {min(seasons)}-{max(seasons)}, {len(E)} player-games, scored {E.y.mean():.1%}")
    for k, c in (("calibrated simulator (current)", "p_cal"), ("TD model (new)", "p_td")):
        out[c] = dict(ll=ll(E[c], E.y), brier=float(np.mean((E[c] - E.y) ** 2)), auc=float(roc_auc_score(E.y, E[c])))
        print(f"  {k:32s} log loss {out[c]['ll']:.4f}  brier {out[c]['brier']:.4f}  AUC {out[c]['auc']:.4f} | by season " +
              " ".join(f"{s}:{ll(x[c], x.y):.4f}" for s, x in E.groupby("season")))
    E["bin"] = pd.cut(E.p_td, [0, .1, .2, .3, .4, .5, .6, .7, 1])
    cal = E.groupby("bin", observed=True).agg(n=("y", "size"), model=("p_td", "mean"), actual=("y", "mean"))
    print("  TD model calibration:\n" + cal.round(3).to_string())
    out["calibration"] = cal.reset_index().astype({"bin": str}).to_dict("records")
    if bets:
        B = pd.read_parquet(bets); B = B[(B.market_key == "anytime_td") & B.result.isin(["over", "under"])]
        M = B.groupby(["game_id", "player_id"]).agg(mkt=("fair_over_mkt", "median")).reset_index()
        J = E.merge(M, on=["game_id", "player_id"])
        print(f"  priced player-games {len(J)}: log loss books {ll(J.mkt, J.y):.4f} | calibrated simulator {ll(J.p_cal, J.y):.4f} | TD model {ll(J.p_td, J.y):.4f}")
        from sklearn.linear_model import LogisticRegression
        J["p_bl"] = np.nan
        for s in sorted(J.season.unique())[1:]:
            tr, te = J[J.season < s], J.season == s
            lr = LogisticRegression(C=10).fit(np.c_[lg(tr.p_td), lg(tr.mkt)], tr.y)
            J.loc[te, "p_bl"] = lr.predict_proba(np.c_[lg(J.loc[te, "p_td"]), lg(J.loc[te, "mkt"])])[:, 1]
        K = J.dropna(subset=["p_bl"])
        print(f"  {K.season.min()}-{K.season.max()} blend of TD model + books (fit on earlier seasons): books {ll(K.mkt, K.y):.4f} vs blend {ll(K.p_bl, K.y):.4f}")
        big = J[(J.mkt - J.p_td).abs() >= .12]
        print(f"  disagreements of 12+ points: {len(big)} (was {int(((J.mkt - J.p_cal).abs() >= .12).sum())} with the current chance); "
              f"actual {big.y.mean():.3f}, books {big.mkt.mean():.3f}, TD model {big.p_td.mean():.3f}")
        out["priced"] = dict(n=int(len(J)), books=ll(J.mkt, J.y), sim=ll(J.p_cal, J.y), td=ll(J.p_td, J.y),
                             blend_books=ll(K.mkt, K.y), blend=ll(K.p_bl, K.y))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--bets"); a = ap.parse_args()
    if a.cmd == "eval":
        r = evaluate(a.bets); json.dump(r, open(OUT / "td_model_eval.json", "w"), indent=1, default=float)
