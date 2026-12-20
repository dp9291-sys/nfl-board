"""Build base tables from nflverse raw data.

Outputs (data/processed):
  games.parquet        one row per game (schedule, Vegas lines, weather, roof)
  team_games.parquet   one row per team per game (volume, pace, PROE, EPA, scoring by drive)
  player_games.parquet one row per player per game (box score + red-zone usage + snaps + injury status)
  plays.parquet        slim play table used for opponent adjustment and yardage distributions
"""
import numpy as np
import pandas as pd
from common import RAW, PROC, FIRST_SEASON, fix_team, parse_weather, implied_team_totals

SEASONS = range(FIRST_SEASON, 2027)

PBP_COLS = [
    "game_id", "play_id", "season", "week", "season_type", "game_date", "home_team", "away_team",
    "posteam", "defteam", "posteam_type", "play_type", "pass", "rush", "qb_dropback", "pass_attempt",
    "rush_attempt", "sack", "qb_scramble", "qb_kneel", "qb_spike", "epa", "success", "xpass", "pass_oe",
    "wp", "score_differential", "game_seconds_remaining", "qtr", "down", "yardline_100", "air_yards",
    "yards_after_catch", "complete_pass", "interception", "passer_player_id", "receiver_player_id",
    "rusher_player_id", "passing_yards", "receiving_yards", "rushing_yards", "touchdown",
    "pass_touchdown", "rush_touchdown", "td_team", "field_goal_attempt", "field_goal_result",
    "extra_point_attempt", "extra_point_result", "two_point_attempt", "kicker_player_id", "fixed_drive",
    "fixed_drive_result", "weather", "roof", "cpoe", "penalty",
]


def load_pbp():
    frames = []
    for s in SEASONS:
        df = pd.read_parquet(RAW / "pbp" / f"play_by_play_{s}.parquet", columns=PBP_COLS)
        frames.append(df)
    p = pd.concat(frames, ignore_index=True)
    for c in ("home_team", "away_team", "posteam", "defteam", "td_team"):
        p[c] = fix_team(p[c])
    return p


def build_games(p):
    s = pd.read_parquet(RAW / "schedules" / "games.parquet")
    s = s[s.season >= FIRST_SEASON].copy()
    s["home_team"] = fix_team(s.home_team); s["away_team"] = fix_team(s.away_team)
    w = p.drop_duplicates("game_id")[["game_id", "weather"]].copy()
    parsed = w.weather.apply(parse_weather)
    w["w_temp"], w["w_wind"], w["w_precip"] = zip(*parsed)
    s = s.merge(w.drop(columns="weather"), on="game_id", how="left")
    s["temp_f"] = s.temp.fillna(s.w_temp)
    s["wind_mph"] = s.wind.fillna(s.w_wind)
    s["precip"] = s.w_precip
    s["indoor"] = s.roof.isin(["dome", "closed"]).astype(float)
    s.loc[s.indoor == 1, ["wind_mph", "precip"]] = 0.0
    s.loc[s.indoor == 1, "temp_f"] = 70.0
    s["home_itt"], s["away_itt"] = implied_team_totals(s.spread_line, s.total_line)
    s["kickoff"] = pd.to_datetime(s.gameday + " " + s.gametime.fillna("13:00"))
    keep = ["game_id", "season", "game_type", "week", "gameday", "kickoff", "away_team", "home_team",
            "away_score", "home_score", "result", "total", "spread_line", "total_line", "home_itt",
            "away_itt", "away_rest", "home_rest", "div_game", "roof", "surface", "temp_f", "wind_mph",
            "precip", "indoor", "stadium", "location"]
    return s[keep]


def build_team_games(p, games):
    p = p[p.posteam.notna()].copy()
    p["neutral"] = (p.wp.between(0.2, 0.8)) & (p.qtr <= 3)
    scrimmage = p[(p.play_type.isin(["pass", "run"])) & (p.qb_kneel == 0) & (p.qb_spike == 0)].copy()
    # seconds between consecutive scrimmage snaps by the same offense inside the same drive (pace)
    scrimmage = scrimmage.sort_values(["game_id", "play_id"])
    nxt = scrimmage.groupby("game_id")[["game_seconds_remaining", "fixed_drive", "posteam"]].shift(-1)
    gap = scrimmage.game_seconds_remaining - nxt.game_seconds_remaining
    ok = (nxt.fixed_drive == scrimmage.fixed_drive) & (nxt.posteam == scrimmage.posteam) & gap.between(1, 60)
    scrimmage["sec_play_neutral"] = np.where(ok & scrimmage.neutral, gap, np.nan)
    scrimmage["pass_oe_raw"] = scrimmage["pass"] - scrimmage["xpass"]
    scrimmage["is_rz"] = scrimmage.yardline_100 <= 20
    g = scrimmage.groupby(["game_id", "posteam"])
    tg = pd.DataFrame({
        "plays": g.size(),
        "dropbacks": g.qb_dropback.sum(),
        "pass_att": g.pass_attempt.sum() - g.sack.sum(),
        "targets": g.receiver_player_id.count(),
        "rush_att": g.rush_attempt.sum(),
        "sacks": g.sack.sum(),
        "epa_play": g.epa.mean(),
        "pass_epa": scrimmage[scrimmage.qb_dropback == 1].groupby(["game_id", "posteam"]).epa.mean(),
        "rush_epa": scrimmage[(scrimmage.rush == 1) & (scrimmage.qb_dropback == 0)].groupby(["game_id", "posteam"]).epa.mean(),
        "neutral_pass_rate": scrimmage[scrimmage.neutral].groupby(["game_id", "posteam"])["pass"].mean(),
        "proe": scrimmage[scrimmage.xpass.notna()].groupby(["game_id", "posteam"]).pass_oe_raw.mean(),
        "sec_per_play": g.sec_play_neutral.mean(),
        "rz_plays": g.is_rz.sum(),
    }).reset_index().rename(columns={"posteam": "team"})
    # drives and scoring by drive
    d = p.groupby(["game_id", "posteam", "fixed_drive"]).agg(res=("fixed_drive_result", "first")).reset_index()
    d = d[~d.res.isin(["End of half", "End of game"]) | True]
    dd = d.groupby(["game_id", "posteam"]).agg(
        drives=("res", "size"),
        td_drives=("res", lambda x: (x == "Touchdown").sum()),
        fg_drives=("res", lambda x: (x == "Field goal").sum()),
    ).reset_index().rename(columns={"posteam": "team"})
    tg = tg.merge(dd, on=["game_id", "team"], how="left")
    # touchdowns by type credited to offense
    tds = p[(p.touchdown == 1) & (p.td_team == p.posteam)]
    tdc = tds.groupby(["game_id", "posteam"]).agg(pass_tds=("pass_touchdown", "sum"), rush_tds=("rush_touchdown", "sum")).reset_index().rename(columns={"posteam": "team"})
    tg = tg.merge(tdc, on=["game_id", "team"], how="left")
    fg = p[p.field_goal_attempt == 1].groupby(["game_id", "posteam"]).agg(fg_att=("field_goal_attempt", "sum"), fg_made=("field_goal_result", lambda x: (x == "made").sum())).reset_index().rename(columns={"posteam": "team"})
    xp = p[p.extra_point_attempt == 1].groupby(["game_id", "posteam"]).agg(xp_made=("extra_point_result", lambda x: (x == "good").sum())).reset_index().rename(columns={"posteam": "team"})
    tg = tg.merge(fg, on=["game_id", "team"], how="left").merge(xp, on=["game_id", "team"], how="left")
    tg[["pass_tds", "rush_tds", "fg_att", "fg_made", "xp_made"]] = tg[["pass_tds", "rush_tds", "fg_att", "fg_made", "xp_made"]].fillna(0)
    # join game context
    gm = games.copy()
    home = gm.assign(team=gm.home_team, opp=gm.away_team, is_home=1, points=gm.home_score, opp_points=gm.away_score,
                     itt=gm.home_itt, opp_itt=gm.away_itt, spread=gm.spread_line, rest=gm.home_rest, opp_rest=gm.away_rest)
    away = gm.assign(team=gm.away_team, opp=gm.home_team, is_home=0, points=gm.away_score, opp_points=gm.home_score,
                     itt=gm.away_itt, opp_itt=gm.home_itt, spread=-gm.spread_line, rest=gm.away_rest, opp_rest=gm.home_rest)
    ctx = pd.concat([home, away])[["game_id", "season", "game_type", "week", "kickoff", "team", "opp", "is_home", "points",
                                   "opp_points", "itt", "opp_itt", "spread", "total_line", "rest", "opp_rest", "div_game",
                                   "temp_f", "wind_mph", "precip", "indoor"]]
    tg = ctx.merge(tg, on=["game_id", "team"], how="left")
    tg["margin"] = tg.points - tg.opp_points
    return tg.sort_values(["kickoff", "game_id", "team"]).reset_index(drop=True)


def build_player_games(p, team_games):
    frames = [pd.read_parquet(RAW / "stats_player" / f"stats_player_week_{s}.parquet") for s in SEASONS]
    sp = pd.concat(frames, ignore_index=True)
    sp["team"] = fix_team(sp.team); sp["opponent_team"] = fix_team(sp.opponent_team)
    keep = ["player_id", "player_display_name", "position", "position_group", "season", "week", "season_type", "game_id",
            "team", "opponent_team", "completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
            "sacks_suffered", "passing_air_yards", "passing_epa", "passing_cpoe", "carries", "rushing_yards", "rushing_tds",
            "rushing_epa", "receptions", "targets", "receiving_yards", "receiving_tds", "receiving_air_yards",
            "receiving_yards_after_catch", "receiving_epa", "special_teams_tds", "fumble_recovery_tds", "fg_made", "fg_att",
            "pat_made", "pat_att"]
    sp = sp[[c for c in keep if c in sp.columns]].copy()
    num = sp.select_dtypes("number").columns.difference(["season", "week"])
    sp[num] = sp[num].fillna(0)
    sp["anytime_td"] = sp.rushing_tds + sp.receiving_tds + sp.special_teams_tds + sp.get("fumble_recovery_tds", 0)
    sp["kicking_points"] = 3 * sp.fg_made + sp.pat_made
    # red-zone / goal-line / end-zone usage from pbp
    sc = p[p.play_type.isin(["pass", "run"])]
    rz_t = sc[(sc.yardline_100 <= 20) & sc.receiver_player_id.notna()].groupby(["game_id", "receiver_player_id"]).size().rename("rz_targets")
    ez_t = sc[sc.receiver_player_id.notna() & (sc.air_yards >= sc.yardline_100)].groupby(["game_id", "receiver_player_id"]).size().rename("ez_targets")
    rz_c = sc[(sc.yardline_100 <= 20) & sc.rusher_player_id.notna()].groupby(["game_id", "rusher_player_id"]).size().rename("rz_carries")
    gl_c = sc[(sc.yardline_100 <= 5) & sc.rusher_player_id.notna()].groupby(["game_id", "rusher_player_id"]).size().rename("gl_carries")
    for s_ in (rz_t, ez_t, rz_c, gl_c):
        s_.index.names = ["game_id", "player_id"]
        sp = sp.merge(s_.reset_index(), on=["game_id", "player_id"], how="left")
    sp[["rz_targets", "ez_targets", "rz_carries", "gl_carries"]] = sp[["rz_targets", "ez_targets", "rz_carries", "gl_carries"]].fillna(0)
    # QB dropbacks (incl. sacks and scrambles)
    db = p[p.qb_dropback == 1].groupby(["game_id", "passer_player_id"]).size().rename("dropbacks")
    scr = p[p.qb_scramble == 1].groupby(["game_id", "rusher_player_id"]).size().rename("scrambles")
    db.index.names = scr.index.names = ["game_id", "player_id"]
    sp = sp.merge(db.reset_index(), on=["game_id", "player_id"], how="left").merge(scr.reset_index(), on=["game_id", "player_id"], how="left")
    sp[["dropbacks", "scrambles"]] = sp[["dropbacks", "scrambles"]].fillna(0)
    # team volume
    tv = team_games[["game_id", "team", "targets", "rush_att", "pass_att", "dropbacks", "rz_plays", "pass_tds", "rush_tds", "kickoff", "is_home"]].rename(
        columns={"targets": "team_targets", "rush_att": "team_rush_att", "pass_att": "team_pass_att", "dropbacks": "team_dropbacks",
                 "rz_plays": "team_rz_plays", "pass_tds": "team_pass_tds", "rush_tds": "team_rush_tds"})
    sp = sp.merge(tv, on=["game_id", "team"], how="left")
    team_rz_t = sp.groupby(["game_id", "team"]).rz_targets.transform("sum")
    team_rz_c = sp.groupby(["game_id", "team"]).rz_carries.transform("sum")
    team_gl_c = sp.groupby(["game_id", "team"]).gl_carries.transform("sum")
    team_ez_t = sp.groupby(["game_id", "team"]).ez_targets.transform("sum")
    team_air = sp.groupby(["game_id", "team"]).receiving_air_yards.transform(lambda x: x.clip(lower=0).sum())
    sp["tgt_share"] = sp.targets / sp.team_targets.replace(0, np.nan)
    sp["carry_share"] = sp.carries / sp.team_rush_att.replace(0, np.nan)
    sp["rz_tgt_share"] = sp.rz_targets / team_rz_t.replace(0, np.nan)
    sp["rz_carry_share"] = sp.rz_carries / team_rz_c.replace(0, np.nan)
    sp["gl_carry_share"] = sp.gl_carries / team_gl_c.replace(0, np.nan)
    sp["ez_tgt_share"] = sp.ez_targets / team_ez_t.replace(0, np.nan)
    sp["air_share"] = sp.receiving_air_yards.clip(lower=0) / team_air.replace(0, np.nan)
    sp["db_share"] = sp.dropbacks / sp.team_dropbacks.replace(0, np.nan)
    # snaps (pfr id -> gsis id)
    players = pd.read_parquet(RAW / "players" / "players.parquet")
    idmap = players[["gsis_id", "pfr_id"]].dropna().drop_duplicates("pfr_id")
    sn = pd.concat([pd.read_parquet(RAW / "snap_counts" / f"snap_counts_{s}.parquet") for s in SEASONS if (RAW / "snap_counts" / f"snap_counts_{s}.parquet").exists()])
    sn = sn.merge(idmap, left_on="pfr_player_id", right_on="pfr_id", how="left")
    sn = sn[sn.gsis_id.notna()][["game_id", "gsis_id", "offense_pct", "offense_snaps"]].drop_duplicates(["game_id", "gsis_id"])
    sp = sp.merge(sn.rename(columns={"gsis_id": "player_id", "offense_pct": "snap_pct", "offense_snaps": "snaps"}), on=["game_id", "player_id"], how="left")
    # add zero-stat games: players who took offensive snaps but recorded no stat (otherwise unders get dropped)
    sn_all = pd.concat([pd.read_parquet(RAW / "snap_counts" / f"snap_counts_{s}.parquet") for s in SEASONS])
    sn_all["team"] = fix_team(sn_all.team); sn_all["opponent"] = fix_team(sn_all.opponent)
    sn_all = sn_all.merge(idmap, left_on="pfr_player_id", right_on="pfr_id", how="left")
    sn_all = sn_all[sn_all.gsis_id.notna() & sn_all.position.isin(["QB", "RB", "WR", "TE", "FB"]) & (sn_all.offense_snaps > 0)]
    have = set(zip(sp.game_id, sp.player_id))
    add = sn_all[[(g, p) not in have for g, p in zip(sn_all.game_id, sn_all.gsis_id)]].drop_duplicates(["game_id", "gsis_id"])
    add = pd.DataFrame({
        "player_id": add.gsis_id.values, "player_display_name": add.player.values, "position": add.position.values,
        "position_group": add.position.values, "season": add.season.values, "week": add.week.values,
        "season_type": np.where(add.game_type.values == "REG", "REG", "POST"), "game_id": add.game_id.values,
        "team": add.team.values, "opponent_team": add.opponent.values, "snap_pct": add.offense_pct.values, "snaps": add.offense_snaps.values})
    add = add.merge(tv, on=["game_id", "team"], how="left")
    for c in ["tgt_share", "carry_share", "air_share", "db_share"]:
        add[c] = 0.0
    add["added_zero_row"] = 1
    sp = pd.concat([sp, add], ignore_index=True)
    sp["added_zero_row"] = sp.added_zero_row.fillna(0)
    for c in ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered", "passing_air_yards",
              "passing_epa", "carries", "rushing_yards", "rushing_tds", "rushing_epa", "receptions", "targets", "receiving_yards",
              "receiving_tds", "receiving_air_yards", "receiving_yards_after_catch", "receiving_epa", "special_teams_tds",
              "fumble_recovery_tds", "fg_made", "fg_att", "pat_made", "pat_att", "anytime_td", "kicking_points", "rz_targets",
              "ez_targets", "rz_carries", "gl_carries", "dropbacks", "scrambles"]:
        if c in sp.columns:
            sp[c] = sp[c].fillna(0)
    # injury report status for this game week (pre-game info)
    inj = pd.concat([pd.read_parquet(RAW / "injuries" / f"injuries_{s}.parquet") for s in SEASONS])
    inj["team"] = fix_team(inj.team)
    inj = inj.drop_duplicates(["season", "week", "game_type", "gsis_id"], keep="last")
    inj["game_type"] = inj.game_type.replace({"REG": "REG"})
    inj_small = inj[["season", "week", "gsis_id", "report_status", "practice_status"]].rename(columns={"gsis_id": "player_id"})
    sp = sp.merge(inj_small.drop_duplicates(["season", "week", "player_id"]), on=["season", "week", "player_id"], how="left")
    sp["status_q"] = (sp.report_status == "Questionable").astype(float)
    sp["status_d"] = (sp.report_status == "Doubtful").astype(float)
    sp["practice_dnp"] = sp.practice_status.fillna("").str.contains("Did Not", case=False).astype(float)
    sp["practice_limited"] = sp.practice_status.fillna("").str.contains("Limited", case=False).astype(float)
    return sp.sort_values(["kickoff", "game_id", "team", "player_id"]).reset_index(drop=True)


def build_roster_activity():
    """Which players were active (any snap) in each game, with position: used to find who is OUT."""
    players = pd.read_parquet(RAW / "players" / "players.parquet")
    idmap = players[["gsis_id", "pfr_id"]].dropna().drop_duplicates("pfr_id")
    sn = pd.concat([pd.read_parquet(RAW / "snap_counts" / f"snap_counts_{s}.parquet") for s in SEASONS])
    sn["team"] = fix_team(sn.team)
    sn = sn.merge(idmap, left_on="pfr_player_id", right_on="pfr_id", how="left")
    sn["player_key"] = sn.gsis_id.fillna("pfr:" + sn.pfr_player_id)
    return sn[["game_id", "season", "week", "team", "player_key", "gsis_id", "player", "position", "offense_pct", "defense_pct", "offense_snaps", "defense_snaps"]]


def main():
    p = load_pbp()
    print("pbp", p.shape, flush=True)
    games = build_games(p)
    tg = build_team_games(p, games)
    pg = build_player_games(p, tg)
    act = build_roster_activity()
    plays = p[p.play_type.isin(["pass", "run"]) & (p.qb_kneel == 0) & (p.qb_spike == 0)][
        ["game_id", "season", "week", "posteam", "defteam", "home_team", "pass", "rush", "qb_dropback", "qb_scramble", "epa",
         "complete_pass", "interception", "pass_touchdown", "passing_yards", "receiving_yards", "rushing_yards", "air_yards",
         "receiver_player_id", "rusher_player_id", "passer_player_id", "yardline_100", "sack"]].copy()
    games.to_parquet(PROC / "games.parquet"); tg.to_parquet(PROC / "team_games.parquet")
    pg.to_parquet(PROC / "player_games.parquet"); act.to_parquet(PROC / "activity.parquet"); plays.to_parquet(PROC / "plays.parquet")
    print("games", games.shape, "team_games", tg.shape, "player_games", pg.shape, "activity", act.shape, "plays", plays.shape)


if __name__ == "__main__":
    main()
