"""Touchdown-opportunity and efficiency features for the anytime-TD model. Every value uses only games played before the
game it describes (decayed sums over earlier games, looked up strictly before kickoff).

From play-by-play (nflverse):
  xtd_pg       expected touchdowns per game from where each carry and target happened (the chance a carry or target from
               that yard line ends in a TD, from 2018-2020 plays: a fixed table, so no game's value depends on later games)
  td_oe_pg     touchdowns minus expected touchdowns per game (finishing), shrunk with 4 games of prior
  i5_share     the player's share of his team's carries inside the 5 while he played
  i10_share    his share of the team's carries + targets inside the 10
From Next Gen Stats (nflverse, weekly):
  ngs_ryoe_pa  rushing yards over expected per attempt (shrunk with 30 attempts of prior)
  ngs_box8     share of his carries against 8+ defenders in the box
  ngs_sep      average separation at the catch point (targets-weighted)
  ngs_yacoe    YAC above expectation per reception
From PFR advanced stats (nflverse, weekly):
  pfr_yaco_pa  rushing yards after contact per carry; pfr_btk_pt broken tackles per touch
"""
import numpy as np
import pandas as pd
from common import RAW
from matchups import _decayed, _asof

HL_OPP, HL_NGS = 8.0, 6.0
BINS = [0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100]


def _read(rel, cols, pattern="*.parquet"):
    out = []
    for f in sorted((RAW / rel).glob(pattern)):
        try:
            out.append(pd.read_parquet(f, columns=cols))
        except Exception:
            pass
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


def _plays():
    p = _read("pbp", ["game_id", "season", "posteam", "play_type", "rush_attempt", "pass_attempt", "sack", "two_point_attempt",
                      "rusher_player_id", "receiver_player_id", "yardline_100", "rush_touchdown", "pass_touchdown", "td_player_id"])
    p = p[p.posteam.notna() & p.yardline_100.notna() & (p.two_point_attempt.fillna(0) == 0)]
    ru = p[(p.rush_attempt == 1) & p.rusher_player_id.notna()].assign(kind="rush", pid=lambda x: x.rusher_player_id,
                                                                       td=lambda x: ((x.rush_touchdown == 1) & (x.td_player_id == x.rusher_player_id)).astype(float))
    ta = p[(p.pass_attempt == 1) & (p.sack.fillna(0) == 0) & p.receiver_player_id.notna()].assign(kind="tgt", pid=lambda x: x.receiver_player_id,
                                                                       td=lambda x: ((x.pass_touchdown == 1) & (x.td_player_id == x.receiver_player_id)).astype(float))
    x = pd.concat([ru, ta])[["game_id", "season", "posteam", "pid", "kind", "yardline_100", "td"]]
    x["bin"] = pd.cut(x.yardline_100, BINS, labels=False, include_lowest=True)
    return x


def opportunity_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: player-game rows (game_id, player_id, kickoff, team). Returns new columns aligned to df.index."""
    res = pd.DataFrame(index=df.index, columns=["xtd_pg", "td_pg", "td_oe_pg", "i5_share", "i10_share"], dtype=float)
    x = _plays()
    if not len(x):
        return res
    ko = df.drop_duplicates("game_id").set_index("game_id").kickoff
    early = x[x.season <= 2020]
    table = early.groupby(["kind", "bin"]).td.mean()
    x = x[x.game_id.isin(ko.index)].copy()
    x["xtd"] = [table.get((k, b), 0.0) for k, b in zip(x.kind, x.bin)]
    x["i5c"] = ((x.kind == "rush") & (x.yardline_100 <= 5)).astype(float)
    x["i10"] = (x.yardline_100 <= 10).astype(float)
    pg = x.groupby(["game_id", "posteam", "pid"]).agg(xtd=("xtd", "sum"), tds=("td", "sum"), i5c=("i5c", "sum"), i10=("i10", "sum")).reset_index()
    tm = x.groupby(["game_id", "posteam"]).agg(t_i5c=("i5c", "sum"), t_i10=("i10", "sum")).reset_index()
    pg = pg.merge(tm, on=["game_id", "posteam"], how="left")
    # games he played with no carry or target still count as games: use the df rows (completed games) as the game list
    played = df[df.game_id.isin(set(x.game_id))][["game_id", "player_id", "team"]].rename(columns={"player_id": "pid", "team": "posteam"})
    pg = played.merge(pg, on=["game_id", "posteam", "pid"], how="left").merge(tm, on=["game_id", "posteam"], how="left", suffixes=("", "_t"))
    pg["t_i5c"] = pg.t_i5c.fillna(pg.t_i5c_t); pg["t_i10"] = pg.t_i10.fillna(pg.t_i10_t)
    pg[["xtd", "tds", "i5c", "i10", "t_i5c", "t_i10"]] = pg[["xtd", "tds", "i5c", "i10", "t_i5c", "t_i10"]].fillna(0)
    pg["g"] = 1.0; pg["kickoff"] = pg.game_id.map(ko)
    d = _decayed(pg, "pid", ["xtd", "tds", "i5c", "i10", "t_i5c", "t_i10", "g"], HL_OPP)
    a = _asof(df, d, "pid", ["xtd", "tds", "i5c", "i10", "t_i5c", "t_i10", "g"], tby="player_id")
    res["xtd_pg"] = a.xtd / a.g
    res["td_pg"] = a.tds / a.g          # recent touchdowns per game (decayed), for display next to xtd_pg
    res["td_oe_pg"] = (a.tds - a.xtd) / (a.g + 4)
    res["i5_share"] = a.i5c / a.t_i5c.where(a.t_i5c > 0)
    res["i10_share"] = a.i10 / a.t_i10.where(a.t_i10 > 0)
    return res


def efficiency_features(df: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    """Next Gen Stats and PFR advanced stats, decayed over earlier weeks. team_games maps (season, week, team) to kickoff."""
    cols = ["ngs_ryoe_pa", "ngs_box8", "ngs_sep", "ngs_yacoe", "pfr_yaco_pa", "pfr_btk_pt"]
    res = pd.DataFrame(index=df.index, columns=cols, dtype=float)
    tko = team_games[["season", "week", "team", "kickoff"]].drop_duplicates(["season", "week", "team"])
    def wk(x, team_col):
        return x.merge(tko, left_on=["season", "week", team_col], right_on=["season", "week", "team"], how="inner")
    try:
        r = pd.read_parquet(RAW / "nextgen_stats" / "ngs_rushing.parquet")
        r = wk(r[r.week > 0], "team_abbr")
        r = r.assign(att=r.rush_attempts.fillna(0), ryoe=r.rush_yards_over_expected.fillna(0), b8=r.percent_attempts_gte_eight_defenders.fillna(0) / 100 * r.rush_attempts.fillna(0))
        d = _decayed(r.rename(columns={"player_gsis_id": "pid"}), "pid", ["att", "ryoe", "b8"], HL_NGS)
        a = _asof(df, d, "pid", ["att", "ryoe", "b8"], tby="player_id")
        res["ngs_ryoe_pa"] = a.ryoe / (a.att + 30); res["ngs_box8"] = a.b8 / a.att.where(a.att > 0)
    except Exception:
        pass
    try:
        c = pd.read_parquet(RAW / "nextgen_stats" / "ngs_receiving.parquet")
        c = wk(c[c.week > 0], "team_abbr")
        c = c.assign(tg=c.targets.fillna(0), rec=c.receptions.fillna(0), sep=c.avg_separation.fillna(0) * c.targets.fillna(0),
                     yoe=c.avg_yac_above_expectation.fillna(0) * c.receptions.fillna(0))
        d = _decayed(c.rename(columns={"player_gsis_id": "pid"}), "pid", ["tg", "rec", "sep", "yoe"], HL_NGS)
        a = _asof(df, d, "pid", ["tg", "rec", "sep", "yoe"], tby="player_id")
        res["ngs_sep"] = a.sep / a.tg.where(a.tg > 0); res["ngs_yacoe"] = a.yoe / (a.rec + 10)
    except Exception:
        pass
    try:
        pl = pd.read_parquet(RAW / "players" / "players.parquet", columns=["gsis_id", "pfr_id"]).dropna().drop_duplicates("pfr_id")
        pmap = pl.set_index("pfr_id").gsis_id
        ru = _read("pfr_advstats", ["game_id", "pfr_player_id", "carries", "rushing_yards_after_contact", "rushing_broken_tackles", "receiving_broken_tackles"], "advstats_week_rush_*.parquet")
        rc = _read("pfr_advstats", ["game_id", "pfr_player_id", "receiving_broken_tackles"], "advstats_week_rec_*.parquet")
        ko = df.drop_duplicates("game_id").set_index("game_id").kickoff
        ru["pid"] = ru.pfr_player_id.map(pmap); rc["pid"] = rc.pfr_player_id.map(pmap)
        ru = ru.dropna(subset=["pid"]).groupby(["game_id", "pid"]).agg(car=("carries", "sum"), yaco=("rushing_yards_after_contact", "sum"), rbt=("rushing_broken_tackles", "sum")).reset_index()
        rc = rc.dropna(subset=["pid"]).groupby(["game_id", "pid"]).agg(cbt=("receiving_broken_tackles", "sum")).reset_index()
        t = ru.merge(rc, on=["game_id", "pid"], how="outer").fillna(0)
        pgm = df[["game_id", "player_id", "receptions"]].rename(columns={"player_id": "pid"}) if "receptions" in df else None
        if pgm is not None:
            t = t.merge(pgm, on=["game_id", "pid"], how="left")
            t["touch"] = t.car + t.receptions.fillna(0)
        else:
            t["touch"] = t.car
        t["bt"] = t.rbt + t.cbt; t["kickoff"] = t.game_id.map(ko); t = t.dropna(subset=["kickoff"])
        d = _decayed(t, "pid", ["car", "yaco", "bt", "touch"], HL_NGS)
        a = _asof(df, d, "pid", ["car", "yaco", "bt", "touch"], tby="player_id")
        res["pfr_yaco_pa"] = (a.yaco + 30 * 2.9) / (a.car + 30); res["pfr_btk_pt"] = (a.bt + 20 * 0.08) / (a.touch + 20)
    except Exception:
        pass
    return res
