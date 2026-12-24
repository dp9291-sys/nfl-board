"""Leak-free feature store.

Every feature for a game uses only information available before kickoff:
  * rolling/EWM stats are computed on prior games (shift(1))
  * opponent-adjusted EPA ridge fits use plays from earlier weeks only
  * availability (who is OUT) uses the active list for that game, which is public ~90 min pre-kick
    (forward mode uses the official injury report instead)
"""
import warnings
import numpy as np
import pandas as pd
from common import PROC, POINTS_PER_WIN
import matchups
import tdfeat
warnings.filterwarnings("ignore")

SKILL = ["QB", "RB", "WR", "TE", "FB"]
HL_SHARE = 4.0     # games, half-life for usage shares
HL_EFF = 10.0      # games, half-life for efficiency
HL_TEAM = 6.0      # games, half-life for team tendencies
HL_ADJ_WEEKS = 10  # weeks, half-life for opponent-adjusted EPA ridge


def tindex(season, week):
    return season * 30 + week


# --------------------------------------------------------------------------- opponent-adjusted EPA
def opponent_adjusted_epa(plays: pd.DataFrame, target_weeks: pd.DataFrame, lam: float = 120.0) -> pd.DataFrame:
    """For every (season, week) in target_weeks fit EPA = mu + off_team - def_team + home on PRIOR plays.

    Returns per (season, week, team): adj_off_pass, adj_def_pass, adj_off_rush, adj_def_rush
    (def values: EPA allowed above average; positive = bad defence)."""
    plays = plays.copy()
    plays["t"] = tindex(plays.season, plays.week)
    plays["is_home"] = (plays.posteam == plays.home_team).astype(float)
    plays["kind"] = np.where(plays.qb_dropback == 1, "pass", np.where(plays.rush == 1, "rush", None))
    plays = plays[plays.kind.notna() & plays.epa.notna()]
    agg = plays.groupby(["t", "kind", "posteam", "defteam", "is_home"]).agg(s=("epa", "sum"), n=("epa", "size")).reset_index()
    teams = sorted(set(agg.posteam) | set(agg.defteam))
    ti = {t: i for i, t in enumerate(teams)}
    T = len(teams)
    out = []
    for kind in ("pass", "rush"):
        a = agg[agg.kind == kind]
        oi = a.posteam.map(ti).to_numpy(); di = a.defteam.map(ti).to_numpy()
        h = a.is_home.to_numpy(); s = a.s.to_numpy(); n = a.n.to_numpy(); tt = a.t.to_numpy()
        for season, week in target_weeks[["season", "week"]].drop_duplicates().itertuples(index=False):
            tq = tindex(season, week)
            m = (tt < tq) & (tt >= tq - 75)
            if m.sum() < 50:
                continue
            w = (0.5 ** ((tq - tt[m]) / HL_ADJ_WEEKS)) * n[m]
            ybar = s[m] / n[m]
            k = m.sum()
            X = np.zeros((k, 2 * T + 2))
            X[:, 0] = 1.0
            X[np.arange(k), 1 + oi[m]] = 1.0
            X[np.arange(k), 1 + T + di[m]] = 1.0
            X[:, -1] = h[m]
            XtW = X.T * w
            A = XtW @ X
            reg = np.full(2 * T + 2, lam / 50.0); reg[0] = 1e-6; reg[-1] = 1e-6
            A += np.diag(reg * w.sum() / 1000.0)
            beta = np.linalg.solve(A, XtW @ ybar)
            out.append(pd.DataFrame({"season": season, "week": week, "team": teams,
                                     f"adj_off_{kind}": beta[1:1 + T], f"adj_def_{kind}": beta[1 + T:1 + 2 * T]}))
    res = pd.concat(out)
    return res.groupby(["season", "week", "team"], as_index=False).first()


# --------------------------------------------------------------------------- team rolling features
def team_features(tg: pd.DataFrame) -> pd.DataFrame:
    tg = tg.sort_values(["team", "kickoff"]).copy()
    cols = ["neutral_pass_rate", "proe", "sec_per_play", "plays", "dropbacks", "pass_att", "targets", "rush_att", "pass_epa",
            "rush_epa", "drives", "td_drives", "fg_drives", "pass_tds", "rush_tds", "rz_plays", "fg_att", "fg_made", "xp_made"]
    for c in cols:
        tg[f"tm_{c}"] = tg.groupby("team")[c].transform(lambda g: g.shift(1).ewm(halflife=HL_TEAM, ignore_na=True).mean())
    # what the team's DEFENCE allows (from the opponent's offensive rows)
    opp = tg[["game_id", "team"] + cols].rename(columns={"team": "opp"}).rename(columns={c: f"allow_{c}" for c in cols})
    tg = tg.merge(opp, on=["game_id", "opp"], how="left")
    for c in ["neutral_pass_rate", "proe", "sec_per_play", "plays", "pass_att", "rush_att", "pass_epa", "rush_epa", "drives", "td_drives", "fg_drives"]:
        tg[f"def_{c}"] = tg.groupby("team")[f"allow_{c}"].transform(lambda g: g.shift(1).ewm(halflife=HL_TEAM, ignore_na=True).mean())
    tg = tg.drop(columns=[c for c in tg.columns if c.startswith("allow_")])
    tg["tm_games"] = tg.groupby("team").cumcount()
    return tg


def prior_ratio(df: pd.DataFrame, num: str, den: str, by: str = "position") -> pd.Series:
    """Group-level ratio sum(num)/sum(den) using only games on EARLIER dates than each row (no look-ahead).
    The first dates of the data (2018 warm-up season) fall back to the 2018 ratio."""
    day = df.kickoff.dt.normalize()
    agg = df.assign(_day=day).groupby([by, "_day"])[[num, den]].sum().sort_index()
    cum = agg.groupby(level=0).cumsum().groupby(level=0).shift(1)
    ratio = cum[num] / cum[den].replace(0, np.nan)
    first_season = df[df.season == df.season.min()]
    fill = (first_season.groupby(by)[num].sum() / first_season.groupby(by)[den].sum().replace(0, np.nan))
    ratio = ratio.fillna(pd.Series(ratio.index.get_level_values(0), index=ratio.index).map(fill))
    return pd.Series(ratio.reindex(pd.MultiIndex.from_arrays([df[by], day])).to_numpy(), index=df.index)


# --------------------------------------------------------------------------- position-vs-defence
def defense_vs_position(pg: pd.DataFrame) -> pd.DataFrame:
    """Opponent rolling yards allowed per target / per carry to each position, relative to league."""
    x = pg[pg.position.isin(["WR", "TE", "RB"])]
    g = x.groupby(["game_id", "kickoff", "opponent_team", "position"]).agg(
        tg=("targets", "sum"), ry=("receiving_yards", "sum"), rec=("receptions", "sum"), ca=("carries", "sum"), rush=("rushing_yards", "sum")).reset_index()
    g = g.sort_values(["opponent_team", "position", "kickoff"])
    for num, den, name in (("ry", "tg", "dvp_ypt"), ("rec", "tg", "dvp_catch"), ("rush", "ca", "dvp_ypc")):
        en = g.groupby(["opponent_team", "position"])[num].transform(lambda s: s.shift(1).ewm(halflife=8, ignore_na=True).mean())
        ed = g.groupby(["opponent_team", "position"])[den].transform(lambda s: s.shift(1).ewm(halflife=8, ignore_na=True).mean())
        g[name] = en / ed.replace(0, np.nan)
    # league baseline per position from EARLIER dates only
    g["season"] = g.kickoff.dt.year.where(g.kickoff.dt.month > 2, g.kickoff.dt.year - 1)
    for name, num, den in (("dvp_ypt", "ry", "tg"), ("dvp_catch", "rec", "tg"), ("dvp_ypc", "rush", "ca")):
        g[name + "_rel"] = g[name] / prior_ratio(g, num, den)
    w = g.pivot_table(index=["game_id", "opponent_team"], columns="position", values=["dvp_ypt_rel", "dvp_catch_rel", "dvp_ypc_rel"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    return w.reset_index()


# --------------------------------------------------------------------------- player rolling features
def _ewm_prev(df, col, hl):
    return df.groupby("player_id")[col].transform(lambda s: s.shift(1).ewm(halflife=hl, ignore_na=True).mean())


def _ewm_post(df, col, hl):
    return df.groupby("player_id")[col].transform(lambda s: s.ewm(halflife=hl, ignore_na=True).mean())


def player_features(pg: pd.DataFrame) -> pd.DataFrame:
    df = pg[pg.position.isin(SKILL + ["K"])].sort_values(["player_id", "kickoff"]).copy()
    df["n_prev"] = df.groupby("player_id").cumcount()
    df["n_prev_season"] = df.groupby(["player_id", "season"]).cumcount()
    share_cols = ["tgt_share", "carry_share", "air_share", "rz_tgt_share", "rz_carry_share", "gl_carry_share", "ez_tgt_share",
                  "snap_pct", "db_share", "targets", "carries", "receptions", "attempts", "completions", "dropbacks", "receiving_yards",
                  "rushing_yards", "passing_yards", "passing_tds", "anytime_td", "kicking_points", "fg_made", "pat_made", "fg_att",
                  "scrambles", "passing_interceptions"]
    for c in share_cols:
        df[f"p_{c}"] = _ewm_prev(df, c, HL_SHARE)
    for c in ("tgt_share", "carry_share", "snap_pct", "targets", "carries", "attempts"):
        df[f"last_{c}"] = df.groupby("player_id")[c].shift(1)
        df[f"lt_{c}"] = _ewm_prev(df, c, 16.0)  # long-term level
    # efficiency: ratio of decayed sums, shrunk towards position means
    eff = {
        "catch_rate": ("receptions", "targets", 30),
        "ypr": ("receiving_yards", "receptions", 25),
        "ypt": ("receiving_yards", "targets", 35),
        "adot": ("receiving_air_yards", "targets", 30),
        "ypc": ("rushing_yards", "carries", 60),
        "rec_epa_t": ("receiving_epa", "targets", 40),
        "rush_epa_c": ("rushing_epa", "carries", 60),
        "cmp_pct": ("completions", "attempts", 150),
        "ypcomp": ("passing_yards", "completions", 120),
        "ypa": ("passing_yards", "attempts", 150),
        "int_rate": ("passing_interceptions", "attempts", 400),
        "ptd_rate": ("passing_tds", "attempts", 300),
        "pass_epa_db": ("passing_epa", "dropbacks", 200),
        "sack_rate": ("sacks_suffered", "dropbacks", 200),
        "rec_td_rate": ("receiving_tds", "targets", 80),
        "rush_td_rate": ("rushing_tds", "carries", 80),
        "fg_pct": ("fg_made", "fg_att", 25),
    }
    alpha = 1 - 0.5 ** (1 / HL_EFF)
    for name, (num, den, k) in eff.items():
        en = _ewm_prev(df, num, HL_EFF); ed = _ewm_prev(df, den, HL_EFF)
        nobs = df.n_prev.clip(lower=1)
        dec_n = (1 - (1 - alpha) ** nobs) / alpha            # decayed number of games
        sum_den = ed * dec_n
        raw = en / ed.replace(0, np.nan)
        prior = prior_ratio(df, num, den)
        df[f"e_{name}"] = ((raw.fillna(0) * sum_den.fillna(0)) + prior * k) / (sum_den.fillna(0) + k)
        df[f"e_{name}_n"] = sum_den.fillna(0)
    # WAR proxy: EPA over replacement per game -> wins
    repl_qb, repl_t, repl_c = -0.10, -0.05, -0.12
    df["epa_or"] = np.where(df.position == "QB",
                            df.passing_epa - repl_qb * df.dropbacks + df.rushing_epa - repl_c * df.carries,
                            df.receiving_epa - repl_t * df.targets + df.rushing_epa - repl_c * df.carries)
    df["war_g"] = df.epa_or / POINTS_PER_WIN
    df["p_war_g"] = _ewm_prev(df, "war_g", 8.0)
    # post-game state (what we know AFTER this game) for teammate-availability logic
    for c in ("tgt_share", "carry_share", "snap_pct", "war_g", "rz_tgt_share", "gl_carry_share", "db_share"):
        df[f"post_{c}"] = _ewm_post(df, c, HL_SHARE if c != "war_g" else 8.0)
    df["post_epa_db"] = ((_ewm_post(df, "passing_epa", HL_EFF).fillna(0) * 1.0) / _ewm_post(df, "dropbacks", HL_EFF).replace(0, np.nan))
    df["days_since"] = df.groupby("player_id").kickoff.diff().dt.days
    df["team_changed"] = (df.groupby("player_id").team.shift(1) != df.team).astype(float)
    df.loc[df.n_prev == 0, "team_changed"] = 0.0
    return df


# --------------------------------------------------------------------------- availability / injury impact
def availability_features(pf: pd.DataFrame, tg: pd.DataFrame, activity: pd.DataFrame) -> pd.DataFrame:
    """Per (game, team): usage and WAR-proxy vacated by regulars who are OUT, QB change, OL/DB/front starters out."""
    tgames = tg[["game_id", "team", "opp", "kickoff"]].sort_values(["team", "kickoff"]).copy()
    tgames["gidx"] = tgames.groupby("team").cumcount()
    post = pf[["player_id", "game_id", "team", "position", "kickoff", "post_tgt_share", "post_carry_share", "post_snap_pct",
               "post_war_g", "post_rz_tgt_share", "post_gl_carry_share", "post_db_share", "post_epa_db", "dropbacks"]]
    post = post.merge(tgames[["game_id", "team", "gidx"]], on=["game_id", "team"], how="left")
    act_off = set(zip(activity.game_id, activity.gsis_id.fillna("")))
    rows = []
    by_team = {t: g for t, g in post.groupby("team")}
    for team, games_t in tgames.groupby("team"):
        hist = by_team.get(team)
        if hist is None:
            continue
        hist = hist.sort_values("kickoff")
        for game_id, gidx, kickoff in games_t[["game_id", "gidx", "kickoff"]].itertuples(index=False):
            win = hist[(hist.gidx < gidx) & (hist.gidx >= gidx - 4)]
            if win.empty:
                rows.append((game_id, team, 0, 0, 0, 0, 0, np.nan, np.nan)); continue
            last = win.groupby("player_id").tail(1)
            last = last[(last.post_snap_pct >= 0.25) | (last.post_tgt_share >= 0.08) | (last.post_carry_share >= 0.15) | (last.post_db_share >= 0.5)]
            out = last[[(game_id, pid) not in act_off for pid in last.player_id]]
            vac_t = out.post_tgt_share.clip(lower=0).sum(); vac_c = out.post_carry_share.clip(lower=0).sum()
            vac_rz = out.post_rz_tgt_share.clip(lower=0).sum(); vac_gl = out.post_gl_carry_share.clip(lower=0).sum()
            war_out = out.post_war_g.clip(lower=0).sum()
            # QB: did the team's primary passer sit?
            qbs = last[last.position == "QB"].sort_values("post_db_share", ascending=False)
            qb_out = float(len(qbs) > 0 and (game_id, qbs.player_id.iloc[0]) not in act_off)
            prev_qb_epa = qbs.post_epa_db.iloc[0] if len(qbs) else np.nan
            rows.append((game_id, team, vac_t, vac_c, vac_rz, vac_gl, war_out, qb_out, prev_qb_epa))
    av = pd.DataFrame(rows, columns=["game_id", "team", "vac_tgt_share", "vac_carry_share", "vac_rz_tgt_share", "vac_gl_carry_share",
                                     "war_out", "qb1_out", "qb1_epa_db"])
    # OL / defensive starters out, from snap activity (includes players with no offensive stats)
    act = activity.copy()
    act["grp"] = np.select([act.position.isin(["T", "G", "C", "OL", "OT", "OG"]), act.position.isin(["CB", "S", "FS", "SS", "DB"]),
                            act.position.isin(["DE", "DT", "NT", "LB", "OLB", "ILB", "MLB", "DL", "EDGE"])], ["OL", "DB", "FRONT"], "OTHER")
    act = act[act.grp != "OTHER"].merge(tgames[["game_id", "team", "gidx"]], on=["game_id", "team"], how="left")
    act["pct"] = np.where(act.grp == "OL", act.offense_pct, act.defense_pct)
    starters = []
    for team, games_t in tgames.groupby("team"):
        h = act[act.team == team]
        for game_id, gidx in games_t[["game_id", "gidx"]].itertuples(index=False):
            win = h[(h.gidx < gidx) & (h.gidx >= gidx - 3)]
            reg = win.groupby(["player_key", "grp"]).pct.mean().reset_index()
            reg = reg[reg.pct >= 0.6]
            here = set(h[h.game_id == game_id].player_key)
            o = reg[~reg.player_key.isin(here)]
            starters.append((game_id, team, (o.grp == "OL").sum(), (o.grp == "DB").sum(), (o.grp == "FRONT").sum()))
    st = pd.DataFrame(starters, columns=["game_id", "team", "ol_out", "db_out", "front_out"])
    av = av.merge(st, on=["game_id", "team"], how="outer")
    return av


def build(future_rows: pd.DataFrame | None = None, future_activity: pd.DataFrame | None = None,
          future_team_rows: pd.DataFrame | None = None):
    pg = pd.read_parquet(PROC / "player_games.parquet")
    tg = pd.read_parquet(PROC / "team_games.parquet")
    plays = pd.read_parquet(PROC / "plays.parquet")
    activity = pd.read_parquet(PROC / "activity.parquet")
    if future_rows is not None:
        pg = pd.concat([pg, future_rows], ignore_index=True)
    if future_team_rows is not None:
        tg = pd.concat([tg[~tg.game_id.isin(future_team_rows.game_id)], future_team_rows], ignore_index=True)
    if future_activity is not None:
        activity = pd.concat([activity, future_activity], ignore_index=True)
    tf = team_features(tg)
    adj = opponent_adjusted_epa(plays, tf[["season", "week"]])
    tf = tf.merge(adj, on=["season", "week", "team"], how="left")
    oadj = adj.rename(columns={"team": "opp", "adj_off_pass": "opp_adj_off_pass", "adj_def_pass": "opp_adj_def_pass",
                               "adj_off_rush": "opp_adj_off_rush", "adj_def_rush": "opp_adj_def_rush"})
    tf = tf.merge(oadj, on=["season", "week", "opp"], how="left")
    # opponent's team tendencies (pace, what their defence allows) for the matchup
    opp_cols = ["tm_sec_per_play", "tm_plays", "tm_neutral_pass_rate", "tm_proe", "tm_drives", "def_pass_epa", "def_rush_epa",
                "def_pass_att", "def_rush_att", "def_proe", "def_plays", "def_td_drives", "def_fg_drives"]
    o = tf[["game_id", "team"] + opp_cols].rename(columns={"team": "opp"}).rename(columns={c: "opp_" + c for c in opp_cols})
    tf = tf.merge(o, on=["game_id", "opp"], how="left")
    pf = player_features(pg)
    # starting QB = first passer of the game (the announced starter); future rows carry is_starter_qb already
    starters = plays[plays.passer_player_id.notna()].groupby(["game_id", "posteam"]).passer_player_id.first().reset_index()
    starters.columns = ["game_id", "team", "starter_qb"]
    if future_rows is not None and "is_starter_qb" in future_rows:
        fs = future_rows[future_rows.is_starter_qb == 1][["game_id", "team", "player_id"]].rename(columns={"player_id": "starter_qb"})
        starters = pd.concat([starters, fs]).drop_duplicates(["game_id", "team"], keep="last")
    pf = pf.merge(starters, on=["game_id", "team"], how="left")
    pf["is_starter_qb"] = (pf.player_id == pf.starter_qb).astype(float)
    sq = pf[pf.is_starter_qb == 1][["game_id", "team", "player_id", "e_pass_epa_db", "e_pass_epa_db_n", "e_cmp_pct", "e_ypa", "p_war_g"]].rename(
        columns={"player_id": "sq_id", "e_pass_epa_db": "sq_epa_db", "e_pass_epa_db_n": "sq_db_n", "e_cmp_pct": "sq_cmp_pct", "e_ypa": "sq_ypa", "p_war_g": "sq_war_g"})
    tf = tf.merge(sq, on=["game_id", "team"], how="left").sort_values(["team", "kickoff"])
    tf["qb_changed"] = (tf.groupby("team").sq_id.shift(1) != tf.sq_id).astype(float)
    tf = pd.concat([tf, matchups.team_matchups(tf)], axis=1)
    av = availability_features(pf, tf, activity)
    tf = tf.merge(av, on=["game_id", "team"], how="left")
    oav = av[["game_id", "team", "db_out", "front_out", "war_out"]].rename(columns={"team": "opp", "db_out": "opp_db_out", "front_out": "opp_front_out", "war_out": "opp_war_out"})
    tf = tf.merge(oav, on=["game_id", "opp"], how="left")
    dvp = defense_vs_position(pg)
    keep_t = [c for c in tf.columns if c not in pf.columns or c in ("game_id", "team")]
    df = pf.merge(tf[keep_t], on=["game_id", "team"], how="left")
    df = df.merge(dvp.rename(columns={"opponent_team": "opp"}), on=["game_id", "opp"], how="left")
    # normalised shares among ACTIVE players (redistributes vacated usage)
    act_key = set(zip(activity.game_id, activity.gsis_id.fillna("")))
    df["is_active"] = [((g, p) in act_key) for g, p in zip(df.game_id, df.player_id)]
    for c in ("tgt_share", "carry_share", "rz_tgt_share", "gl_carry_share", "air_share"):
        s = df[f"p_{c}"].fillna(0).clip(lower=0) * df.is_active
        tot = s.groupby([df.game_id, df.team]).transform("sum")
        df[f"n_{c}"] = np.where(tot > 0, s / tot, np.nan)
    df = pd.concat([df, matchups.coverage_matchups(df, activity)], axis=1)
    df = pd.concat([df, tdfeat.opportunity_features(df), tdfeat.efficiency_features(df, tf[["season", "week", "team", "kickoff"]])], axis=1)
    df["is_playoff"] = (df.season_type == "POST").astype(float)
    df.to_parquet(PROC / "features.parquet")
    tf.to_parquet(PROC / "team_features.parquet")
    return df, tf


if __name__ == "__main__":
    import time
    t0 = time.time()
    df, tf = build()
    print(df.shape, tf.shape, round(time.time() - t0, 1), "s")
