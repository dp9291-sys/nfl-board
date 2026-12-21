"""Walk-forward projection backtest against actual results.

For each test season S (2021..2026): fit every component on seasons < S, predict simulator inputs for
season S, simulate every completed game, and score each prop-relevant player on each market.
Also saves per-season fitted artefacts (sim inputs, dispersion, yardage tables) so the odds backtest
can re-run the simulator at the exact posted lines without refitting.
"""
import pickle
import zlib
import sys
import time
import numpy as np
import pandas as pd
from common import PROC, OUT, MARKETS
from model import fit_all, predict_params, save_disp, drift_correct
from simulate import simulate_game, build_tables, pit, wind_factor, WIND_BASE

STAT_BY_POS = {
    "QB": ["pass_yds", "pass_att", "pass_cmp", "pass_tds", "pass_int", "rush_yds", "rush_att", "anytime_td"],
    "RB": ["rush_yds", "rush_att", "receptions", "rec_yds", "anytime_td"],
    "WR": ["receptions", "rec_yds", "anytime_td"],
    "TE": ["receptions", "rec_yds", "anytime_td"],
    "K": ["kick_pts"],
}
NAIVE = {"pass_yds": "p_passing_yards", "pass_att": "p_attempts", "pass_cmp": "p_completions", "pass_tds": "p_passing_tds",
         "pass_int": "p_passing_interceptions", "rush_yds": "p_rushing_yards", "rush_att": "p_carries", "rec_yds": "p_receiving_yards",
         "receptions": "p_receptions", "anytime_td": "p_anytime_td", "kick_pts": "p_kicking_points"}


def prop_like(r) -> bool:
    if r.position == "QB":
        return r.is_starter_qb == 1
    if r.position in ("RB", "FB"):
        return (r.p_carry_share or 0) >= 0.2 or (r.p_tgt_share or 0) >= 0.08
    if r.position in ("WR", "TE"):
        return (r.p_tgt_share or 0) >= 0.09
    return r.position == "K"


def fit_wind_k(season):
    """Strength of the wind adjustment for `season`, from earlier seasons' backtests only (walk-forward): least squares of
    the passing-yards shortfall on raw projection x (wind - 10 mph) in outdoor games with wind over 10 mph. Raw = projection
    before any wind scaling (mean / wind_scale). Clipped to [0, 0.02] per mph."""
    files = [OUT / f"proj_backtest_{s}.parquet" for s in range(2018, season)]
    files = [f for f in files if f.exists()]
    if not files:
        return 0.0, 0
    x = pd.concat([pd.read_parquet(f) for f in files])
    x = x[(x.market == "pass_yds") & x.actual.notna()]
    g = pd.read_parquet(PROC / "games.parquet", columns=["game_id", "wind_mph", "indoor"])
    x = x.merge(g, on="game_id", how="left")
    raw = x["mean"] / (x["wind_scale"] if "wind_scale" in x else 1.0)
    m = (x.indoor == 0) & (x.wind_mph > WIND_BASE)
    xx = (raw * (x.wind_mph - WIND_BASE))[m]; yy = (raw - x.actual)[m]
    if len(xx) < 30:
        return 0.0, int(len(xx))
    return float(np.clip((xx * yy).sum() / (xx * xx).sum(), 0.0, 0.02)), int(len(xx))


def season_artifacts(feat, tfeat, plays, season):
    res = fit_all(feat, tfeat, season, plays)
    res["disp"]["wind_k"], res["disp"]["wind_k_n"] = fit_wind_k(season)
    pdf, tdf = predict_params(res, feat[feat.season == season], tfeat[tfeat.season == season])
    pdf, tdf = drift_correct(pdf, tdf)
    kick = feat[(feat.season == season) & (feat.position == "K") & feat.is_active][["game_id", "team", "player_id", "player_display_name", "e_fg_pct",
                                                                                     "kicking_points", "p_kicking_points", "n_prev", "season", "week", "kickoff"]]
    art = {"pdf": pdf, "tdf": tdf, "kick": kick, "disp": res["disp"], "raw_tables": res["tables"], "models": {**res["player"], **res["team"]}}
    with open(PROC / f"artifacts_{season}.pkl", "wb") as f:
        pickle.dump(art, f)
    save_disp(res, OUT / f"dispersion_{season}.json")
    return art


def run_season(art, n_sims=3000, only_completed=True):
    pdf, tdf, kick, disp = art["pdf"], art["tdf"], art["kick"], art["disp"]
    tables = build_tables(art["raw_tables"])
    rows = []
    rng = np.random.default_rng(7)
    games = tdf[tdf.points.notna()] if only_completed else tdf
    for gid, tr in games.groupby("game_id"):
        if len(tr) != 2 or tr.mu_pass_att.isna().any() or tr.itt.isna().any():
            continue
        pl = pdf[pdf.game_id == gid]
        kk = kick[kick.game_id == gid]
        sims = simulate_game(tr, pl, kk, disp, tables, n_sims=n_sims, seed=zlib.crc32(gid.encode()))
        wsc = wind_factor(tr, disp.get("wind_k", 0.0))
        for r in pl.itertuples(index=False):
            if not prop_like(r):
                continue
            pos = "RB" if r.position == "FB" else r.position
            st = sims.get(r.player_id, {})
            for mk in STAT_BY_POS.get(pos, []):
                col = MARKETS[mk][1]
                if col not in st:
                    continue
                a = st[col]; y = getattr(r, col)
                naive = getattr(r, NAIVE[mk]) if pd.notna(getattr(r, NAIVE[mk])) else np.nan
                line = 0.5 if mk in ("anytime_td",) else (np.floor(naive) + 0.5 if pd.notna(naive) else np.nan)
                rows.append(dict(game_id=gid, season=r.season, week=r.week, player_id=r.player_id, name=r.player_display_name,
                                 team=r.team, position=pos, market=mk, actual=y, mean=a.mean(), median=np.median(a), sd=a.std(),
                                 q10=np.quantile(a, 0.1), q90=np.quantile(a, 0.9), pit=pit(a, y, rng), naive=naive, syn_line=line,
                                 p_over_syn=float(np.mean(a > line)) if pd.notna(line) else np.nan,
                                 wind_scale=wsc if mk in ("pass_yds", "rec_yds") else 1.0))
        for k in kk.itertuples(index=False):
            if k.player_id in sims and k.n_prev >= 1:
                a = sims[k.player_id]["kicking_points"]; y = k.kicking_points
                naive = k.p_kicking_points; line = np.floor(naive) + 0.5 if pd.notna(naive) else np.nan
                rows.append(dict(game_id=gid, season=k.season, week=k.week, player_id=k.player_id, name=k.player_display_name,
                                 team=k.team, position="K", market="kick_pts", actual=y, mean=a.mean(), median=np.median(a), sd=a.std(),
                                 q10=np.quantile(a, 0.1), q90=np.quantile(a, 0.9), pit=pit(a, y, rng), naive=naive, syn_line=line,
                                 p_over_syn=float(np.mean(a > line)) if pd.notna(line) else np.nan))
    return pd.DataFrame(rows)


def main(seasons):
    feat = pd.read_parquet(PROC / "features.parquet")
    tfeat = pd.read_parquet(PROC / "team_features.parquet")
    plays = pd.read_parquet(PROC / "plays.parquet")
    allres = []
    for s in seasons:
        t0 = time.time()
        art = season_artifacts(feat, tfeat, plays, s)
        t1 = time.time()
        r = run_season(art)
        r.to_parquet(OUT / f"proj_backtest_{s}.parquet")
        allres.append(r)
        print(f"season {s}: fit {t1 - t0:.0f}s, sim {time.time() - t1:.0f}s, rows {len(r)}, wind_k {art['disp'].get('wind_k', 0):.4f} "
              f"(from {art['disp'].get('wind_k_n', 0)} windy QB games in earlier seasons)", flush=True)
    return pd.concat(allres)


if __name__ == "__main__":
    seasons = [int(x) for x in sys.argv[1:]] or list(range(2021, 2027))
    main(seasons)
