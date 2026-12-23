"""Component models (LightGBM + small linear models) that feed the game simulator.

Walk-forward: for test season S, models are fit on seasons < S. The last training season is
first held out to pick the number of boosting rounds and to estimate dispersion parameters
(so dispersion reflects genuine out-of-sample error, not in-sample fit), then models are refit
on all seasons < S.
"""
import json
import warnings
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from common import PROC

warnings.filterwarnings("ignore")
TRAIN_FROM = 2019
SHARE_CAL = False   # isotonic share calibration (fit_all): off until it passes the validation gate on its own

TEAM_FEATS = ["itt", "opp_itt", "spread", "total_line", "is_home", "rest", "opp_rest", "div_game", "temp_f", "wind_mph", "precip",
              "indoor", "tm_neutral_pass_rate", "tm_proe", "tm_sec_per_play", "tm_plays", "tm_pass_att", "tm_rush_att", "tm_dropbacks",
              "tm_drives", "tm_pass_epa", "tm_rush_epa", "adj_off_pass", "adj_off_rush", "adj_def_pass", "adj_def_rush",
              "opp_adj_off_pass", "opp_adj_off_rush", "opp_adj_def_pass", "opp_adj_def_rush", "opp_tm_sec_per_play", "opp_tm_plays",
              "opp_tm_neutral_pass_rate", "opp_tm_proe", "opp_def_pass_att", "opp_def_rush_att", "opp_def_proe", "opp_def_plays",
              "sq_epa_db", "sq_db_n", "qb_changed", "war_out", "ol_out", "opp_db_out", "opp_front_out", "opp_war_out", "is_playoff"]

PF_COMMON = ["n_prev", "n_prev_season", "team_changed", "days_since", "status_q", "status_d", "practice_dnp", "practice_limited",
             "is_home", "itt", "opp_itt", "spread", "total_line", "wind_mph", "temp_f", "precip", "indoor", "sq_epa_db", "qb_changed",
             "war_out", "vac_tgt_share", "vac_carry_share", "vac_rz_tgt_share", "vac_gl_carry_share", "ol_out", "opp_db_out",
             "opp_front_out", "tm_proe", "tm_neutral_pass_rate", "tm_sec_per_play", "adj_off_pass", "adj_off_rush",
             "opp_adj_def_pass", "opp_adj_def_rush", "pos_code", "is_playoff", "p_war_g"]
F = {
    "tgt": PF_COMMON + ["p_tgt_share", "n_tgt_share", "last_tgt_share", "lt_tgt_share", "p_air_share", "n_air_share", "p_snap_pct",
                        "last_snap_pct", "lt_snap_pct", "p_rz_tgt_share", "p_ez_tgt_share", "p_targets", "e_adot", "e_catch_rate",
                        "e_ypt", "p_carry_share", "dvp_ypt_rel_pos"],
    "carry": PF_COMMON + ["p_carry_share", "n_carry_share", "last_carry_share", "lt_carry_share", "p_rz_carry_share",
                          "p_gl_carry_share", "n_gl_carry_share", "p_snap_pct", "last_snap_pct", "p_carries", "p_tgt_share", "e_ypc",
                          "e_rush_epa_c", "dvp_ypc_rel_pos", "p_scrambles", "p_db_share", "is_starter_qb"],
    "catch": PF_COMMON + ["e_catch_rate", "e_catch_rate_n", "e_adot", "e_ypr", "p_tgt_share", "dvp_catch_rel_pos", "sq_cmp_pct"],
    "ypr": PF_COMMON + ["e_ypr", "e_ypr_n", "e_adot", "e_ypt", "e_rec_epa_t", "p_tgt_share", "p_air_share", "dvp_ypt_rel_pos", "sq_ypa"],
    "ypc": PF_COMMON + ["e_ypc", "e_ypc_n", "e_rush_epa_c", "p_carry_share", "dvp_ypc_rel_pos", "p_scrambles", "is_starter_qb"],
    "cmp": PF_COMMON + ["e_cmp_pct", "e_cmp_pct_n", "e_ypa", "e_ypcomp", "e_pass_epa_db", "e_sack_rate", "e_int_rate"],
    "ypcomp": PF_COMMON + ["e_ypcomp", "e_ypcomp_n", "e_ypa", "e_cmp_pct", "e_pass_epa_db", "e_sack_rate", "e_ptd_rate"],
    "int": PF_COMMON + ["e_int_rate", "e_int_rate_n", "e_cmp_pct", "e_pass_epa_db", "e_ypa"],
}
F["rectd"] = F["tgt"] + ["e_rec_td_rate", "e_ypr"]
F["rushtd"] = F["carry"] + ["e_rush_td_rate"]
# matchup features for the touchdown models (matchups.py); PROPS_TD_FEATS picks groups for experiments
TD_FEATS = {"rz": ["tm_rz_td_rate", "opp_def_rz_td_rate"], "blitz": ["opp_blitz_rate", "sq_blitz_delta", "blitz_edge"],
            "cov": ["cov_ypt_rel", "cov_td_rel"]}
# Dec 2026 walk-forward test (2023-2026): none of the groups improved calibrated anytime-TD log loss beyond noise (all three
# -0.1%, flipping sign by season; without red zone +0.1%), so they stay out of the model and are shown as context only
_tdf = [g for g in os.environ.get("PROPS_TD_FEATS", "none").split(",") if g in TD_FEATS]
F["rectd"] = F["rectd"] + [c for g in _tdf for c in TD_FEATS[g]]
F["rushtd"] = F["rushtd"] + [c for g in _tdf if g == "rz" for c in TD_FEATS[g]]

LGB_PARAMS = dict(learning_rate=0.03, num_leaves=24, min_child_samples=60, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.7, reg_lambda=2.0, verbose=-1, n_jobs=2)


def prep_player(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pos_code"] = df.position.map({"QB": 0, "RB": 1, "FB": 1, "WR": 2, "TE": 3, "K": 4}).astype(float)
    for k in ("ypt", "catch", "ypc"):
        col = np.full(len(df), np.nan)
        for pos in ("WR", "TE", "RB"):
            c = f"dvp_{k}_rel_{pos}"
            if c in df:
                col = np.where(df.position.replace({"FB": "RB"}) == pos, df[c], col)
        df[f"dvp_{k}_rel_pos"] = col
    df["days_since"] = df.days_since.clip(upper=60)
    return df


def _fit(X, y, w, Xv=None, yv=None, wv=None, objective="regression", n_rounds=None):
    params = dict(LGB_PARAMS, objective=objective)
    if n_rounds is None:
        m = lgb.LGBMRegressor(n_estimators=1500, **params)
        m.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)], eval_sample_weight=[wv],
              callbacks=[lgb.early_stopping(60, verbose=False)])
        return m, max(50, m.best_iteration_ or 300)
    m = lgb.LGBMRegressor(n_estimators=n_rounds, **params)
    m.fit(X, y, sample_weight=w)
    return m, n_rounds


# --------------------------------------------------------------------------- task definitions
def player_tasks(df):
    """(name, row-mask, target, weight, features, objective)"""
    skill = df.position.isin(["WR", "TE", "RB", "FB"])
    rushers = df.position.isin(["RB", "FB", "WR"]) | (df.is_starter_qb == 1)
    qb = (df.is_starter_qb == 1) & (df.attempts >= 5)
    tw = df.team_targets.clip(lower=1)
    return [
        ("tgt", skill & (df.team_targets > 0), df.tgt_share, tw, F["tgt"], "regression"),
        ("carry", rushers & (df.team_rush_att > 0), df.carry_share, df.team_rush_att.clip(lower=1), F["carry"], "regression"),
        ("catch", skill & (df.targets > 0), df.receptions / df.targets.replace(0, np.nan), df.targets, F["catch"], "regression"),
        ("ypr", skill & (df.receptions > 0), df.receiving_yards / df.receptions.replace(0, np.nan), df.receptions, F["ypr"], "regression"),
        ("ypc", rushers & (df.carries > 0), df.rushing_yards / df.carries.replace(0, np.nan), df.carries, F["ypc"], "regression"),
        ("cmp", qb, df.completions / df.attempts.replace(0, np.nan), df.attempts, F["cmp"], "regression"),
        ("ypcomp", qb & (df.completions > 0), df.passing_yards / df.completions.replace(0, np.nan), df.completions, F["ypcomp"], "regression"),
        ("int", qb, df.passing_interceptions / df.attempts.replace(0, np.nan), df.attempts, F["int"], "regression"),
        ("rectd", skill, df.receiving_tds, pd.Series(1.0, index=df.index), F["rectd"], "poisson"),
        ("rushtd", rushers, df.rushing_tds, pd.Series(1.0, index=df.index), F["rushtd"], "poisson"),
    ]


def team_tasks(tf):
    return [("pass_att", tf.pass_att), ("rush_att", tf.rush_att)]


def eligible_players(df):
    return df[(df.n_prev >= 1) & df.position.isin(["QB", "RB", "FB", "WR", "TE"]) & df.is_active]


# --------------------------------------------------------------------------- dispersion estimation
def betabin_kappa(y, n, m):
    m = np.clip(m, 1e-4, 1 - 1e-4)
    A = np.sum((y - n * m) ** 2) - np.sum(n * m * (1 - m))
    B = np.sum(n * m * (1 - m) * (n - 1))
    if A <= 0:
        return 200.0
    return float(np.clip(B / A - 1, 2.0, 500.0))


def gamma_noise_var(y, k, s, mu, var):
    """Var of game-level multiplicative efficiency noise for yards = s * g * sum_k(per-play yards)."""
    r2 = (y - s * k * mu) ** 2
    a = np.sum(s ** 2 * k * var)
    b = np.sum(s ** 2 * k ** 2 * mu ** 2)
    return float(np.clip((r2.sum() - a) / b, 0.0, 0.5))


# --------------------------------------------------------------------------- yardage tables
def per_play_tables(plays: pd.DataFrame, seasons):
    """Empirical per-play yardage pmfs on an integer grid, by position group."""
    p = plays[plays.season.isin(seasons)]
    pos = pd.read_parquet(PROC / "player_games.parquet", columns=["player_id", "position"]).drop_duplicates("player_id").set_index("player_id").position
    out = {}
    rec = p[(p.complete_pass == 1) & p.receiver_player_id.notna()].copy()
    rec["pos"] = rec.receiver_player_id.map(pos).replace({"FB": "RB"})
    for g in ("WR", "TE", "RB"):
        out[f"rec_{g}"] = rec.loc[rec.pos == g, "receiving_yards"].dropna().to_numpy()
    ru = p[(p.rush == 1) & p.rusher_player_id.notna()].copy()
    ru["pos"] = ru.rusher_player_id.map(pos).replace({"FB": "RB", "TE": "WR"})
    for g in ("RB", "QB", "WR"):
        out[f"rush_{g}"] = ru.loc[ru.pos == g, "rushing_yards"].dropna().to_numpy()
    out["pass"] = p.loc[(p.complete_pass == 1), "passing_yards"].dropna().to_numpy()
    return out


def fit_all(feat: pd.DataFrame, tfeat: pd.DataFrame, test_season: int, plays: pd.DataFrame):
    """Fit every component for one walk-forward season. Returns dict of models + dispersion params."""
    df = prep_player(eligible_players(feat))
    df = df[df.kickoff.notna()]
    tf = tfeat[tfeat.pass_att.notna() & tfeat.points.notna()].copy()
    tf["is_playoff"] = (tf.game_type != "REG").astype(float)
    tr_seasons = list(range(TRAIN_FROM, test_season))
    val_season = test_season - 1
    res = {"player": {}, "team": {}, "disp": {}, "season": test_season}
    # ---- player components
    vpred = {}
    for name, mask, y, w, feats, obj in player_tasks(df):
        d = df[mask & y.notna()]
        yy = y[mask & y.notna()]; ww = w[mask & y.notna()]
        tr = d.season.isin(tr_seasons[:-1]); va = d.season == val_season
        m1, n_r = _fit(d.loc[tr, feats], yy[tr], ww[tr], d.loc[va, feats], yy[va], ww[va], objective=obj)
        vpred[name] = pd.Series(m1.predict(d.loc[va, feats]), index=d.index[va])
        m2, _ = _fit(d.loc[d.season.isin(tr_seasons), feats], yy[d.season.isin(tr_seasons)], ww[d.season.isin(tr_seasons)],
                     objective=obj, n_rounds=n_r)
        res["player"][name] = (m2, feats)
    # ---- share calibration (held-out season): each share model is fit player by player, so a team's predicted shares
    # don't add up (carries ~1.04: rare ball-carriers over-predicted 2x, TEs 6x, lead backs 3% low). Map predicted share ->
    # actual share by position group, then use the calibrated predictions for the dispersion fits below.
    from sklearn.isotonic import IsotonicRegression
    grp = df.position.replace({"FB": "RB"})
    for stat, share, groups in ((("carry", "carry_share", ("RB", "QB", "WR", "TE")), ("tgt", "tgt_share", ("RB", "WR", "TE"))) if SHARE_CAL else ()):
        cal = {}
        for g in groups:
            ix = vpred[stat].index[(grp.loc[vpred[stat].index] == g).to_numpy()]
            y = df.loc[ix, share]; ok = y.notna()
            if ok.sum() < 200:
                continue
            iso = IsotonicRegression(y_min=0.0, increasing=True, out_of_bounds="clip").fit(vpred[stat][ix][ok].clip(lower=0), y[ok])
            xs, ys = iso.X_thresholds_, iso.y_thresholds_
            cal[g] = [xs.tolist(), ys.tolist()]
            vpred[stat].loc[ix] = np.interp(vpred[stat][ix].clip(lower=0), xs, ys)
        res["disp"][f"cal_{stat}"] = cal
    # volume the shares are measured against: summed player carries run a little above the play-by-play rush count
    tv = df[df.season.isin(tr_seasons)].groupby(["game_id", "team"]).agg(c=("carries", "sum"), ra=("team_rush_att", "first"),
                                                                           t=("targets", "sum"), ta=("team_targets", "first"))
    res["disp"]["carry_pool_ratio"] = float(tv.c.sum() / tv.ra.sum())
    res["disp"]["tgt_pool_ratio"] = float(tv.t.sum() / tv.ta.sum())
    # ---- team volume components
    for name, y in team_tasks(tf):
        tr = tf.season.isin(tr_seasons[:-1]); va = tf.season == val_season
        m1, n_r = _fit(tf.loc[tr, TEAM_FEATS], y[tr], None, tf.loc[va, TEAM_FEATS], y[va], None)
        m2, _ = _fit(tf.loc[tf.season.isin(tr_seasons), TEAM_FEATS], y[tf.season.isin(tr_seasons)], None, n_rounds=n_r)
        res["team"][name] = (m2, TEAM_FEATS)
        # conditional response to realised game script (margin/total surprise) on held-out season
        v = tf[va].copy()
        v["pred"] = m1.predict(v[TEAM_FEATS])
        Xs = np.column_stack([v.margin - v.spread, (v.points + v.opp_points) - v.total_line, np.ones(len(v))])
        beta, *_ = np.linalg.lstsq(Xs, (y[va] - v.pred).to_numpy(), rcond=None)
        resid = (y[va] - v.pred).to_numpy() - Xs @ beta
        res["disp"][f"{name}_beta_margin"] = float(beta[0]); res["disp"][f"{name}_beta_total"] = float(beta[1])
        res["disp"][f"{name}_resid_sd"] = float(resid.std())
    # ---- drives & scoring per drive (linear, all training seasons)
    t = tf[tf.season.isin(tr_seasons) & tf.drives.notna()]
    Xd = np.column_stack([np.ones(len(t)), t.tm_drives.fillna(11), t.opp_tm_drives if "opp_tm_drives" in t else t.tm_drives.fillna(11),
                          t.tm_sec_per_play.fillna(31), t.opp_tm_sec_per_play.fillna(31), t.total_line])
    bd, *_ = np.linalg.lstsq(Xd, t.drives.to_numpy(), rcond=None)
    res["disp"]["drives_beta"] = bd.tolist()
    res["disp"]["drives_sd"] = float((t.drives - Xd @ bd).std())
    Xs = np.column_stack([np.ones(len(t)), t.itt])
    res["disp"]["td_rate_beta"] = np.linalg.lstsq(Xs, (t.td_drives / t.drives).to_numpy(), rcond=None)[0].tolist()
    res["disp"]["fg_rate_beta"] = np.linalg.lstsq(Xs, (t.fg_drives / t.drives).to_numpy(), rcond=None)[0].tolist()
    res["disp"]["pass_td_frac"] = float(t.pass_tds.sum() / (t.pass_tds.sum() + t.rush_tds.sum()))
    res["disp"]["xp_rate"] = float(t.xp_made.sum() / max(1, (t.pass_tds + t.rush_tds).sum()))
    # ---- dispersion on the held-out season
    tables = per_play_tables(plays, tr_seasons)
    res["tables"] = tables
    v = df[df.season == val_season]
    def pmu(key):
        a = tables[key]; return a.mean(), a.var()
    for pos_set, tag in ((["WR", "TE"], "wrte"), (["RB", "FB"], "rb")):
        x = v[v.position.isin(pos_set) & v.index.isin(vpred["tgt"].index)]
        res["disp"][f"kappa_tgt_{tag}"] = betabin_kappa(x.targets.to_numpy(), x.team_targets.to_numpy(), vpred["tgt"][x.index].to_numpy())
    for pos_set, tag in ((["RB", "FB"], "rb"), (["QB"], "qb"), (["WR"], "wr")):
        x = v[v.position.isin(pos_set) & v.index.isin(vpred["carry"].index)]
        if len(x) > 50:
            res["disp"][f"kappa_carry_{tag}"] = betabin_kappa(x.carries.to_numpy(), x.team_rush_att.to_numpy(), vpred["carry"][x.index].to_numpy())
    x = v[v.index.isin(vpred["catch"].index)]
    res["disp"]["kappa_catch"] = betabin_kappa(x.receptions.to_numpy(), x.targets.to_numpy(), vpred["catch"][x.index].to_numpy())
    x = v[v.index.isin(vpred["cmp"].index)]
    res["disp"]["kappa_cmp"] = betabin_kappa(x.completions.to_numpy(), x.attempts.to_numpy(), vpred["cmp"][x.index].to_numpy())
    # yards game-level noise
    for g in ("WR", "TE", "RB"):
        x = v[(v.position.replace({"FB": "RB"}) == g) & v.index.isin(vpred["ypr"].index)]
        mu, var = pmu(f"rec_{g}")
        s = vpred["ypr"][x.index].to_numpy() / mu
        res["disp"][f"g_rec_{g}"] = gamma_noise_var(x.receiving_yards.to_numpy(), x.receptions.to_numpy(), s, mu, var)
    for g, sel in (("RB", v.position.isin(["RB", "FB"])), ("QB", v.position == "QB"), ("WR", v.position.isin(["WR", "TE"]))):
        x = v[sel & v.index.isin(vpred["ypc"].index)]
        mu, var = pmu(f"rush_{g}")
        s = vpred["ypc"][x.index].to_numpy() / mu
        res["disp"][f"g_rush_{g}"] = gamma_noise_var(x.rushing_yards.to_numpy(), x.carries.to_numpy(), s, mu, var)
    x = v[v.index.isin(vpred["ypcomp"].index)]
    mu, var = pmu("pass")
    s = vpred["ypcomp"][x.index].to_numpy() / mu
    res["disp"]["g_pass"] = gamma_noise_var(x.passing_yards.to_numpy(), x.completions.to_numpy(), s, mu, var)
    # starter share of team attempts
    q = df[(df.is_starter_qb == 1) & df.season.isin(tr_seasons)]
    sh = (q.attempts / q.team_pass_att.replace(0, np.nan)).clip(0.01, 0.999).dropna()
    mbar, vbar = sh.mean(), sh.var()
    res["disp"]["qb_share_a"] = float(mbar * (mbar * (1 - mbar) / vbar - 1)); res["disp"]["qb_share_b"] = float((1 - mbar) * (mbar * (1 - mbar) / vbar - 1))
    res["disp"]["targets_per_att"] = float(tf.loc[tf.season.isin(tr_seasons), "targets"].sum() / tf.loc[tf.season.isin(tr_seasons), "pass_att"].sum())
    return res


def predict_params(res, feat: pd.DataFrame, tfeat: pd.DataFrame):
    """Produce simulator inputs for every eligible player-game and team-game in feat/tfeat."""
    df = prep_player(eligible_players(feat))
    tf = tfeat.copy(); tf["is_playoff"] = (tf.game_type != "REG").astype(float)
    for name, (m, feats) in res["team"].items():
        tf[f"mu_{name}"] = m.predict(tf[feats])
    for name, (m, feats) in res["player"].items():
        df[f"m_{name}"] = m.predict(df[feats])
    df["m_tgt"] = df.m_tgt.clip(0.0, 0.6); df["m_carry"] = df.m_carry.clip(0.0, 0.95)
    disp = res.get("disp") or {}
    grp = df.position.replace({"FB": "RB"})
    for stat, key in (("m_carry", "cal_carry"), ("m_tgt", "cal_tgt")):
        for g, (xs, ys) in (disp.get(key) or {}).items():
            m = grp == g
            df.loc[m, stat] = np.interp(df.loc[m, stat].to_numpy(), xs, ys)
    df["m_catch"] = df.m_catch.clip(0.2, 0.95); df["m_cmp"] = df.m_cmp.clip(0.4, 0.8)
    df["m_int"] = df.m_int.clip(0.003, 0.08); df["m_ypr"] = df.m_ypr.clip(3, 25); df["m_ypc"] = df.m_ypc.clip(0.5, 9)
    df["m_ypcomp"] = df.m_ypcomp.clip(7, 16)
    df.loc[~df.position.isin(["WR", "TE", "RB", "FB"]), ["m_tgt", "m_rectd"]] = 0.0
    return df, tf


def drift_correct(pdf: pd.DataFrame, tdf: pd.DataFrame, hl_weeks: float = 4.0):
    """Online league-level bias correction using only PRIOR weeks of the current season.
    Handles league-wide shifts (e.g. a season where everyone passes less) that tree models cannot extrapolate."""
    tdf = tdf.copy(); pdf = pdf.copy()
    weeks = sorted(tdf.week.unique())
    for col, act in (("mu_pass_att", "pass_att"), ("mu_rush_att", "rush_att")):
        done = tdf[tdf[act].notna() & tdf.points.notna()]
        wk_res = (done[act] - done[col]).groupby(done.week).mean()
        corr = {}
        for w in weeks:
            prev = wk_res[wk_res.index < w]
            if len(prev) == 0:
                corr[w] = 0.0; continue
            wts = 0.5 ** ((w - prev.index.to_numpy()) / hl_weeks)
            n_eff = wts.sum()
            corr[w] = float((prev.to_numpy() * wts).sum() / (n_eff + 1.0))   # shrink toward 0 with 1 pseudo-week
        tdf[col] = tdf[col] + tdf.week.map(corr).fillna(0.0)
    q = pdf[(pdf.is_starter_qb == 1)]
    for col, num, den in (("m_ypcomp", "passing_yards", "completions"), ("m_cmp", "completions", "attempts")):
        done = q[q[den] > 0]
        wk = done.groupby("week").apply(lambda g: g[num].sum() / g[den].sum() - np.average(g[col], weights=g[den]))
        corr = {}
        for w in weeks:
            prev = wk[wk.index < w]
            wts = 0.5 ** ((w - prev.index.to_numpy()) / hl_weeks) if len(prev) else np.array([])
            corr[w] = float((prev.to_numpy() * wts).sum() / (wts.sum() + 1.0)) if len(prev) else 0.0
        pdf[col] = pdf[col] + pdf.week.map(corr).fillna(0.0) * (pdf.is_starter_qb == 1)
    return pdf, tdf


def save_disp(res, path):
    json.dump(res["disp"], open(path, "w"), indent=1)
