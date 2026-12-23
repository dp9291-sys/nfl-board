"""Matchup features. Every value uses only games played before the game it describes.

Team level (one row per team-game):
  tm_rz_td_rate       the offense's touchdowns per red-zone trip (decayed over recent games)
  opp_def_rz_td_rate  the same, allowed by the opponent's defense
  opp_blitz_rate      share of dropbacks the opponent's defense blitzes (FTN charting, 2022 on)
  sq_blitz_delta      the starting QB's EPA per dropback when blitzed minus when not (shrunk toward league)
  blitz_edge          opp_blitz_rate x sq_blitz_delta: how much the opponent's blitz habit helps (+) or hurts (-) this QB

Player level (receivers):
  cov_ypt_rel, cov_td_rel   yards and touchdowns per target allowed by the defenders the receiver is likely to face,
                            relative to league. Free data has no record of who covered whom, so this is an estimate:
                            the defense's cornerbacks are ranked by recent snap share (CB1, CB2, slot) and matched to
                            the receiver's rank in his team's target share (WR1 -> CB1, WR2 -> CB2, others -> slot);
                            tight ends face the defense's top two safeties and linebackers, backs its top two linebackers.
                            Defender stats are PFR charting (targets, yards and TDs allowed when the defender was the
                            nearest defender), shrunk toward league with 25 targets of prior.
"""
import numpy as np
import pandas as pd
from common import RAW

HL_RZ, HL_BLITZ_D, HL_QB, HL_DEF, HL_SNAP = 8.0, 6.0, 10.0, 10.0, 4.0
K_QB, K_DEF = 60.0, 25.0          # prior weight: dropbacks for the QB split, targets for defenders
# league anchors for the shrinkage, fixed from the first seasons of each source so no game's value depends on later games
# (computing them from all data made every row move when recent weeks were removed: the leak test caught it)
LG_RZ_TD = 0.5896                 # red-zone trips ending in a TD, 2018-2020
LG_EPA_BLITZ, LG_EPA_NOBLITZ = -0.0149, 0.0251   # EPA per dropback, 2022 (first FTN season)
LG_YPT, LG_TDPT = 7.5321, 0.04773  # yards and TDs allowed per target, PFR 2018
GRP = {"CB": "CB", "DB": "CB", "S": "S", "SS": "S", "FS": "S", "SAF": "S",
       "LB": "LB", "ILB": "LB", "OLB": "LB", "MLB": "LB"}


def _read(rel, cols):
    out = []
    for f in sorted((RAW / rel).glob("*.parquet")):
        try:
            out.append(pd.read_parquet(f, columns=cols))
        except Exception:
            pass
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


def _decayed(df, by, cols, hl):
    """Decayed running sums per group in kickoff order, INCLUDING the row's own game (used with a strictly-earlier as-of
    lookup, so a game never sees itself). Each earlier game counts 0.5 ** (games ago / hl)."""
    d = 0.5 ** (1.0 / hl)
    df = df.sort_values([by, "kickoff"]).reset_index(drop=True)
    vals = df[cols].to_numpy(dtype=float); keys = df[by].to_numpy(); out = np.zeros_like(vals)
    acc = np.zeros(len(cols)); prev = None
    for i in range(len(df)):
        if keys[i] != prev:
            acc = np.zeros(len(cols)); prev = keys[i]
        acc = acc * d + np.nan_to_num(vals[i]); out[i] = acc
    res = df[[by, "kickoff"]].copy()
    for j, c in enumerate(cols):
        res[c] = out[:, j]
    return res


def _asof(target, hist, by, cols, tby=None):
    """Latest hist row for the same key strictly before each target row's kickoff. target index must be unique."""
    tby = tby or by
    t = target[[tby, "kickoff"]].rename(columns={tby: "_k"}).reset_index().rename(columns={"index": "_i"})
    t = t[t._k.notna() & t.kickoff.notna()].sort_values("kickoff")
    h = hist[[by, "kickoff"] + cols].rename(columns={by: "_k"}).dropna(subset=["_k", "kickoff"]).sort_values("kickoff")
    t["kickoff"] = pd.to_datetime(t.kickoff, utc=True); h["kickoff"] = pd.to_datetime(h.kickoff, utc=True)
    m = pd.merge_asof(t, h, on="kickoff", by="_k", allow_exact_matches=False)
    return m.set_index("_i")[cols].reindex(target.index)


def team_matchups(tf: pd.DataFrame) -> pd.DataFrame:
    """tf: team-game rows with game_id, team, opp, kickoff, sq_id. Returns new columns aligned to tf.index."""
    tf = tf.copy(); tf["kickoff"] = pd.to_datetime(tf.kickoff, utc=True)
    ko = tf.drop_duplicates("game_id").set_index("game_id").kickoff
    pbp = _read("pbp", ["game_id", "play_id", "posteam", "defteam", "qb_dropback", "epa", "passer_player_id",
                        "fixed_drive", "fixed_drive_result", "drive_inside20"])
    pbp = pbp[pbp.posteam.notna() & pbp.game_id.isin(ko.index)]
    out = pd.DataFrame(index=tf.index)
    # red-zone finishing
    dr = pbp[pbp.fixed_drive.notna()].groupby(["game_id", "posteam", "defteam", "fixed_drive"]).agg(
        rz=("drive_inside20", "max"), res=("fixed_drive_result", "first")).reset_index()
    dr["rz"] = dr.rz.fillna(0); dr["rz_td"] = ((dr.rz == 1) & (dr.res == "Touchdown")).astype(float)
    g = dr.groupby(["game_id", "posteam", "defteam"]).agg(trips=("rz", "sum"), tds=("rz_td", "sum")).reset_index()
    g["kickoff"] = g.game_id.map(ko)
    lg = LG_RZ_TD
    off = _decayed(g.rename(columns={"posteam": "k"}), "k", ["trips", "tds"], HL_RZ)
    dfn = _decayed(g.rename(columns={"defteam": "k"}), "k", ["trips", "tds"], HL_RZ)
    a = _asof(tf, off, "k", ["trips", "tds"], tby="team"); out["tm_rz_td_rate"] = (a.tds + 4 * lg) / (a.trips + 4)
    b = _asof(tf, dfn, "k", ["trips", "tds"], tby="opp"); out["opp_def_rz_td_rate"] = (b.tds + 4 * lg) / (b.trips + 4)
    # blitz (FTN charting)
    ftn = _read("ftn_charting", ["nflverse_game_id", "nflverse_play_id", "n_blitzers"]).rename(
        columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
    out["opp_blitz_rate"] = np.nan; out["sq_blitz_delta"] = np.nan
    if len(ftn):
        ftn["play_id"] = pd.to_numeric(ftn.play_id, errors="coerce")
        db = pbp[pbp.qb_dropback == 1].merge(ftn, on=["game_id", "play_id"], how="inner")
        db["bl"] = (db.n_blitzers.fillna(0) > 0).astype(float); db["nb"] = 1 - db.bl
        d = db.groupby(["game_id", "defteam"]).agg(n=("bl", "size"), b=("bl", "sum")).reset_index(); d["kickoff"] = d.game_id.map(ko)
        dd = _decayed(d, "defteam", ["n", "b"], HL_BLITZ_D)
        c = _asof(tf, dd, "defteam", ["n", "b"], tby="opp"); out["opp_blitz_rate"] = c.b / c.n.replace(0, np.nan)
        q = db[db.passer_player_id.notna()].assign(eb=lambda x: x.epa.fillna(0) * x.bl, en=lambda x: x.epa.fillna(0) * x.nb)
        qg = q.groupby(["game_id", "passer_player_id"]).agg(b=("bl", "sum"), nb=("nb", "sum"), eb=("eb", "sum"), en=("en", "sum")).reset_index()
        qg["kickoff"] = qg.game_id.map(ko)
        Lb, Ln = LG_EPA_BLITZ, LG_EPA_NOBLITZ
        qd = _decayed(qg, "passer_player_id", ["b", "nb", "eb", "en"], HL_QB)
        e = _asof(tf, qd, "passer_player_id", ["b", "nb", "eb", "en"], tby="sq_id")
        out["sq_blitz_delta"] = (e.eb + K_QB * Lb) / (e.b + K_QB) - (e.en + K_QB * Ln) / (e.nb + K_QB)
    out["blitz_edge"] = out.opp_blitz_rate * out.sq_blitz_delta
    return out


def coverage_matchups(df: pd.DataFrame, activity: pd.DataFrame) -> pd.DataFrame:
    """df: player-game rows (game_id, team, opp, kickoff, player_id, position, n_tgt_share, p_tgt_share).
    activity: who played / is expected to play each game (game_id, team, gsis_id, position, defense_pct)."""
    res = pd.DataFrame(index=df.index, columns=["cov_ypt_rel", "cov_td_rel"], dtype=float)
    adv = _read("pfr_advstats", ["game_id", "pfr_player_id", "def_targets", "def_yards_allowed", "def_receiving_td_allowed"])
    if not len(adv):
        return res
    pl = pd.read_parquet(RAW / "players" / "players.parquet", columns=["gsis_id", "pfr_id", "position"])
    pmap = pl.dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id").set_index("pfr_id").gsis_id
    ppos = pl.dropna(subset=["gsis_id"]).drop_duplicates("gsis_id").set_index("gsis_id").position
    adv["gsis_id"] = adv.pfr_player_id.map(pmap)
    adv = adv.dropna(subset=["gsis_id"]).groupby(["game_id", "gsis_id"])[["def_targets", "def_yards_allowed", "def_receiving_td_allowed"]].sum().reset_index()
    ko = df.drop_duplicates("game_id").set_index("game_id").kickoff
    act = activity[activity.gsis_id.notna() & activity.game_id.isin(ko.index)].copy()
    act["grp"] = act.position.map(GRP).fillna(act.gsis_id.map(ppos).map(GRP))
    act = act[act.grp.notna()].drop_duplicates(["game_id", "gsis_id"])
    act["kickoff"] = act.game_id.map(ko)
    # history: completed games only (snap share known)
    hist = act[act.defense_pct.notna()].merge(adv, on=["game_id", "gsis_id"], how="left").fillna(
        {"def_targets": 0, "def_yards_allowed": 0, "def_receiving_td_allowed": 0})
    if not len(hist):
        return res
    Lypt, Ltd = LG_YPT, LG_TDPT
    hs = _decayed(hist.rename(columns={"def_targets": "tg", "def_yards_allowed": "yd", "def_receiving_td_allowed": "td"}),
                  "gsis_id", ["tg", "yd", "td"], HL_DEF)
    hsnap = hist[["gsis_id", "kickoff", "defense_pct"]].sort_values(["gsis_id", "kickoff"]).copy()
    hsnap["snap"] = hsnap.groupby("gsis_id").defense_pct.transform(lambda s: s.ewm(halflife=HL_SNAP).mean())
    act = act.reset_index(drop=True)
    act[["tg", "yd", "td"]] = _asof(act, hs, "gsis_id", ["tg", "yd", "td"]).to_numpy()
    act["snap"] = _asof(act, hsnap, "gsis_id", ["snap"])["snap"].to_numpy()
    act[["tg", "yd", "td", "snap"]] = act[["tg", "yd", "td", "snap"]].fillna(0)
    act["rk"] = act.groupby(["game_id", "team", "grp"]).snap.rank(ascending=False, method="first")
    def pool(sel):
        p = sel.groupby(["game_id", "team"])[["tg", "yd", "td"]].sum()
        return pd.DataFrame({"ypt": (p.yd + K_DEF * Lypt) / (p.tg + K_DEF) / Lypt, "tdr": (p.td + K_DEF * Ltd) / (p.tg + K_DEF) / Ltd})
    cb = {k: pool(act[(act.grp == "CB") & (act.rk == k)]) for k in (1, 2, 3)}
    te = pool(act[act.grp.isin(["S", "LB"]) & (act.rk <= 2)])
    rb = pool(act[(act.grp == "LB") & (act.rk <= 2)])
    x = df[["game_id", "team", "opp", "position", "n_tgt_share", "p_tgt_share"]].copy()
    x["sh"] = x.n_tgt_share.fillna(x.p_tgt_share).fillna(0)
    wr = x.position == "WR"
    x["wr_rk"] = np.nan
    x.loc[wr, "wr_rk"] = x[wr].groupby(["game_id", "team"]).sh.rank(ascending=False, method="first").clip(upper=3)
    key = pd.MultiIndex.from_arrays([x.game_id, x.opp])
    for c, src in (("cov_ypt_rel", "ypt"), ("cov_td_rel", "tdr")):
        v = np.full(len(x), np.nan)
        for k in (1, 2, 3):
            m = (x.wr_rk == k).to_numpy()
            if m.any():
                v[m] = cb[k][src].reindex(key[m]).to_numpy()
        m = (x.position == "TE").to_numpy(); v[m] = te[src].reindex(key[m]).to_numpy()
        m = x.position.isin(["RB", "FB"]).to_numpy(); v[m] = rb[src].reindex(key[m]).to_numpy()
        res[c] = v
    return res
