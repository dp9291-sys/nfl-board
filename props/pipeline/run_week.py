"""Forward-looking weekly run: projections, fair prices and a bet card for upcoming games.

  python src/run_week.py                       # games in the next 8 days
  python src/run_week.py --days 3 --sims 10000
  python src/run_week.py --qb NE="Drake Maye"  # override a starting QB

Uses (if present) data/odds/upcoming_props.csv and upcoming_games.csv from `odds_api.py upcoming`.
Without odds files it still writes projections + fair lines.
Weather comes from Open-Meteo (free, no key) for outdoor/retractable stadiums.
"""
import argparse
import datetime as dt
import json
import pickle
import urllib.request
import zlib
import numpy as np
import pandas as pd
import build_base
import features
from common import RAW, PROC, OUT, MARKETS, fix_team
from model import predict_params, drift_correct
from simulate import simulate_game, build_tables
from stadiums import STADIUMS
from match_odds import pair_and_devig, attach_ids, consensus

POS = ["QB", "RB", "FB", "WR", "TE", "K"]
REPORT_MARKETS = {"QB": ["pass_yds", "pass_att", "pass_cmp", "pass_tds", "pass_int", "rush_yds", "rush_att", "anytime_td"],
                  "RB": ["rush_yds", "rush_att", "receptions", "rec_yds", "anytime_td"], "FB": ["receptions", "rec_yds", "anytime_td"],
                  "WR": ["receptions", "rec_yds", "rush_yds", "anytime_td"], "TE": ["receptions", "rec_yds", "anytime_td"], "K": ["kick_pts"]}


def forecast(team_home, kickoff_utc):
    lat, lon, roof = STADIUMS.get(team_home, (None, None, "outdoor"))
    if lat is None or roof == "dome":
        return dict(temp_f=70.0, wind_mph=0.0, precip=0.0, indoor=1.0)
    d = kickoff_utc.strftime("%Y-%m-%d")
    url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly=temperature_2m,wind_speed_10m,"
           f"precipitation_probability&temperature_unit=fahrenheit&wind_speed_unit=mph&timezone=UTC&start_date={d}&end_date={d}")
    try:
        js = json.loads(urllib.request.urlopen(url, timeout=15).read())
        h = js["hourly"]; i = min(range(len(h["time"])), key=lambda k: abs(pd.Timestamp(h["time"][k]) - pd.Timestamp(kickoff_utc.replace(tzinfo=None))))
        t, w, pp = h["temperature_2m"][i], h["wind_speed_10m"][i], h["precipitation_probability"][i] or 0
        if roof == "retractable" and (t < 55 or pp >= 40):
            return dict(temp_f=70.0, wind_mph=0.0, precip=0.0, indoor=1.0)
        return dict(temp_f=t, wind_mph=w, precip=float(pp >= 50), indoor=0.0)
    except Exception:
        # no forecast: a retractable roof is almost always closed from November to February, so treat it as indoors then
        if roof == "retractable" and kickoff_utc.month in (11, 12, 1, 2):
            return dict(temp_f=70.0, wind_mph=0.0, precip=0.0, indoor=1.0)
        return dict(temp_f=np.nan, wind_mph=np.nan, precip=np.nan, indoor=0.0 if roof == "outdoor" else np.nan)


def market_lines(games_upcoming):
    """Consensus DK/FD spread & total for upcoming games (overrides nflverse lines when available)."""
    f = PROC.parent / "odds" / "upcoming_games.csv"
    if not f.exists():
        return {}
    g = pd.read_csv(f)
    out = {}
    for (home, away), x in g.groupby(["home", "away"]):
        sp = x[(x.market == "spreads") & (x.side == home)].line.median()
        tot = x[(x.market == "totals") & (x.side == "Over")].line.median()
        if pd.notna(sp) and pd.notna(tot):
            out[(home, away)] = (-sp, tot)  # nflverse convention: positive = home favoured
    return out


def climate(g, games):
    """Typical weather for an outdoor game with no forecast: median temperature and wind of past games at the same stadium
    (else the same home team, else every outdoor game) within a month of this date. The models never saw missing weather
    in training (10 of 4,454 games), so leaving it blank shifts them arbitrarily (team pass attempts -3%, TD rates -9 to -21%)."""
    h = games[(games.indoor == 0) & games.temp_f.notna() & games.result.notna()]
    m = pd.Timestamp(g.kickoff).month
    h = h[h.kickoff.dt.month.isin({(m - 2) % 12 + 1, m, m % 12 + 1})]
    for sel in (h[h.stadium == getattr(g, "stadium", None)], h[h.home_team == g.home_team], h):
        if len(sel) >= 5:
            return dict(temp_f=float(sel.temp_f.median()), wind_mph=float(sel.wind_mph.median()), precip=0.0, indoor=0.0, src="typical")
    return dict(temp_f=50.0, wind_mph=8.0, precip=0.0, indoor=0.0, src="typical")


def build_future(season, upcoming, qb_override, out_override=None):
    pg = pd.read_parquet(PROC / "player_games.parquet")
    ros = pd.read_parquet(RAW / "weekly_rosters" / f"roster_weekly_{season}.parquet")
    ros = ros[ros.week == ros.week.max()]
    ros["team"] = fix_team(ros.team)
    inj = pd.read_parquet(RAW / "injuries" / f"injuries_{season}.parquet")
    inj["team"] = fix_team(inj.team)
    dc = pd.read_parquet(RAW / "depth_charts" / f"depth_charts_{season}.parquet")
    dc = dc[dc.dt == dc.dt.max()]; dc["team"] = fix_team(dc.team)
    played = pg[pg.season == season]
    # who actually took offensive snaps in each team's last two games that have snap counts (the backtest's "active" is
    # "played at least one snap"; the roster alone also counts healthy scratches, which thins everyone's usage share)
    snaps = pd.read_parquet(PROC / "activity.parquet", columns=["game_id", "season", "team", "gsis_id", "offense_snaps"])
    snaps = snaps[snaps.season == season]; snaps["team"] = fix_team(snaps.team)
    kick_of = pg.drop_duplicates("game_id").set_index("game_id").kickoff
    snaps["kickoff"] = snaps.game_id.map(kick_of)
    recent = {}
    for team, x in snaps.dropna(subset=["kickoff"]).groupby("team"):
        last2 = x.drop_duplicates("game_id").sort_values("kickoff").game_id.tail(2)
        recent[team] = set(x[x.game_id.isin(last2) & (x.offense_snaps.fillna(0) > 0)].gsis_id)
    top2 = set(dc[dc.pos_rank.astype(float) <= 2].gsis_id)
    rows, act, notes = [], [], []
    # late scratches / game-day inactives the injury feed doesn't have yet: ["Ollie Gordon II", "MIA=Ollie Gordon II"]
    forced = []
    for x in (out_override or []):
        t, _, n = x.rpartition("=")
        forced.append((fix_team(pd.Series([t]))[0] if t else None, n.strip().lower()))
    for g in upcoming.itertuples(index=False):
        wk_inj = inj[(inj.week == g.week)]   # this week's report only; the board's Refresh injuries button covers later news
        out_ids = set(wk_inj[wk_inj.report_status.isin(["Out", "Doubtful"])].gsis_id)
        for t, n in forced:
            m = ros[(ros.full_name.str.lower() == n) & (ros.team.isin([g.home_team, g.away_team]) if t is None else (ros.team == t))]
            if len(m) and m.team.iloc[0] in (g.home_team, g.away_team):
                out_ids |= set(m.gsis_id)
        status = wk_inj.drop_duplicates("gsis_id", keep="last").set_index("gsis_id")
        for team, opp, home in ((g.home_team, g.away_team, 1), (g.away_team, g.home_team, 0)):
            r = ros[(ros.team == team) & (ros.status == "ACT")]
            active = r[~r.gsis_id.isin(out_ids)]
            # skill players must look likely to suit up: snaps in the last two games, top two on the depth chart, or listed
            # Questionable (being considered); healthy scratches and recent call-ups don't dilute the usage split
            q_ids = set(wk_inj[wk_inj.report_status == "Questionable"].gsis_id)
            skill = active.position.isin(["RB", "FB", "WR", "TE"])
            likely = active.gsis_id.isin(recent.get(team, set()) | top2 | q_ids)
            if team in recent:   # no snap history yet (week 1): keep the roster
                active = active[~skill | likely]
            for p in active.itertuples(index=False):
                act.append(dict(game_id=g.game_id, season=season, week=g.week, team=team, player_key=p.gsis_id, gsis_id=p.gsis_id,
                                player=p.full_name, position=p.depth_chart_position or p.position, offense_pct=np.nan, defense_pct=np.nan,
                                offense_snaps=np.nan, defense_snaps=np.nan))
            # starting QB: last game's starter unless out; else depth chart QB1; CLI override wins
            last = played[(played.team == team) & (played.position == "QB")].sort_values("kickoff")
            last_g = last[last.game_id == last.game_id.iloc[-1]].sort_values("dropbacks", ascending=False) if len(last) else last
            cand = [pid for pid in last_g.player_id if pid in set(active.gsis_id)]
            dq = dc[(dc.team == team) & (dc.pos_abb == "QB")].sort_values("pos_rank")
            dq = [pid for pid in dq.gsis_id if pid in set(active.gsis_id)]
            starter = cand[0] if cand else (dq[0] if dq else None)
            if team in qb_override:
                m = active[active.full_name.str.lower() == qb_override[team].lower()]
                starter = m.gsis_id.iloc[0] if len(m) else starter
            if dq and starter != dq[0]:
                notes.append(f"{team}: using {active.set_index('gsis_id').full_name.get(starter)} at QB (depth chart lists "
                             f"{active.set_index('gsis_id').full_name.get(dq[0])}); override with --qb {team}=\"Name\"")
            for p in active[active.position.isin(POS)].itertuples(index=False):
                st = status.loc[p.gsis_id] if p.gsis_id in status.index else None
                rows.append(dict(player_id=p.gsis_id, player_display_name=p.full_name, position=p.position, position_group=p.position,
                                 season=season, week=g.week, season_type="REG" if g.game_type == "REG" else "POST", game_id=g.game_id,
                                 team=team, opponent_team=opp, kickoff=g.kickoff, is_home=home,
                                 report_status=None if st is None else st.report_status,
                                 practice_status=None if st is None else st.practice_status,
                                 status_q=float(st is not None and st.report_status == "Questionable"), status_d=0.0,
                                 practice_dnp=float(st is not None and "Did Not" in str(st.practice_status)),
                                 practice_limited=float(st is not None and "Limited" in str(st.practice_status)),
                                 is_starter_qb=float(p.gsis_id == starter)))
    return pd.DataFrame(rows), pd.DataFrame(act), notes


def kelly(p, dec, frac=0.25, cap=0.015):
    b = dec - 1
    f = (p * b - (1 - p)) / b
    return float(np.clip(f * frac, 0, cap))


def simulate_upcoming(days=8.0, sims=10000, now=None, qb_override=None, wx_override=None, out_override=None, live_cal=None):
    """Rebuild data, features and simulations for games kicking off in the next `days` days.
    Returns dict(upcoming, season, sims_by_game, pdf, tdf, kick, feat, notes, now)."""
    qb_override = qb_override or {}
    now = pd.Timestamp(now) if now else pd.Timestamp.now('UTC').tz_localize(None)
    build_base.main()
    games = pd.read_parquet(PROC / "games.parquet")
    # nflverse kickoff is US/Eastern local time
    games["kick_utc"] = games.kickoff.dt.tz_localize("US/Eastern", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC").dt.tz_localize(None)
    upcoming = games[games.result.isna() & (games.kick_utc >= now - pd.Timedelta(hours=3)) & (games.kick_utc <= now + pd.Timedelta(days=days))].copy()
    if upcoming.empty:
        return None
    season = int(upcoming.season.max())
    fut, fut_act, notes = build_future(season, upcoming, qb_override, out_override)
    tg = pd.read_parquet(PROC / "team_games.parquet")
    ft = tg[tg.game_id.isin(upcoming.game_id)].copy()
    ml = market_lines(upcoming)
    wx_used = {}
    for g in upcoming.itertuples(index=False):
        sp, tot = ml.get((g.home_team, g.away_team), (g.spread_line, g.total_line))
        wx = forecast(g.home_team, g.kick_utc.to_pydatetime())
        if wx_override and g.game_id in wx_override and pd.isna(wx.get("temp_f", np.nan)):
            o = wx_override[g.game_id]   # e.g. AccuWeather forecast gathered by the refresh session
            wx = dict(temp_f=float(o["temp_f"]), wind_mph=float(o["wind_mph"]), precip=float(o.get("precip", 0)), indoor=float(o.get("indoor", 0)))
        if g.roof in ("dome", "closed"):
            wx = dict(temp_f=70.0, wind_mph=0.0, precip=0.0, indoor=1.0)
        if wx.get("indoor") != 1.0 and pd.isna(wx.get("temp_f", np.nan)):
            wx = climate(g, games)   # never send an outdoor game to the models with blank weather
        elif wx_override and g.game_id in wx_override:
            wx["src"] = "forecast"
        wx_used[g.game_id] = dict(wx, spread=float(sp), total=float(tot))
        for team, sign in ((g.home_team, 1), (g.away_team, -1)):
            m = (ft.game_id == g.game_id) & (ft.team == team)
            ft.loc[m, "spread"] = sign * sp; ft.loc[m, "total_line"] = tot
            ft.loc[m, "itt"] = (tot + sign * sp) / 2; ft.loc[m, "opp_itt"] = (tot - sign * sp) / 2
            for k, v in wx.items():
                if k != "src":
                    ft.loc[m, k] = v
    feat, tfeat = features.build(future_rows=fut, future_activity=fut_act, future_team_rows=ft)
    art = pickle.load(open(PROC / f"artifacts_{season}.pkl", "rb"))
    models = art["models"]
    res = {"player": {k: v for k, v in models.items() if k not in ("pass_att", "rush_att")},
           "team": {k: v for k, v in models.items() if k in ("pass_att", "rush_att")},
           "disp": art["disp"]}   # share calibration lives here: the live board must apply it exactly as the backtest does
    cur_f = feat[feat.season == season]; cur_t = tfeat[tfeat.season == season]
    pdf, tdf = predict_params(res, cur_f, cur_t)
    pdf, tdf = drift_correct(pdf, tdf)
    if live_cal and abs(live_cal.get("carry", 1.0) - 1.0) > 1e-9:
        # live rushing correction (qa_gate.py parity): built on Saturday, the board can't know game-day scratches, so carry
        # shares come out lower than in the backtest the rules were tested on; scale them back to that scale
        up = pdf.game_id.isin(upcoming.game_id)
        pdf.loc[up, "m_carry"] = (pdf.loc[up, "m_carry"] * live_cal["carry"]).clip(upper=0.95)
    tables = build_tables(art["raw_tables"])
    kick = cur_f[(cur_f.position == "K") & cur_f.is_active]
    # One kicker per team: two can be on the active roster (an injured starter, a kickoff specialist).
    # Pick the one who most recently attempted a FG or PAT for this team in a COMPLETED game; future rows
    # don't count, so the pick is the same for every upcoming week.
    pgk = pd.read_parquet(PROC / "player_games.parquet", columns=["player_id", "team", "position", "kickoff", "fg_att", "pat_att"])
    pgk = pgk[(pgk.position == "K") & ((pgk.fg_att.fillna(0) + pgk.pat_att.fillna(0)) > 0)]
    last_kick = pgk.groupby(["team", "player_id"]).kickoff.max().rename("_last").reset_index()
    kick = kick.merge(last_kick, on=["team", "player_id"], how="left")
    kick = kick.assign(_k=kick.p_fg_att.fillna(0)).sort_values(["_last", "_k"], ascending=[False, False], na_position="last").drop_duplicates(["game_id", "team"])
    kick = kick[["game_id", "team", "player_id", "player_display_name", "e_fg_pct"]]
    sims_by_game = {}
    for gid in upcoming.game_id:
        tr = tdf[tdf.game_id == gid]
        sims_by_game[gid] = simulate_game(tr, pdf[pdf.game_id == gid], kick[kick.game_id == gid], art["disp"], tables,
                                          n_sims=sims, seed=zlib.crc32(gid.encode()))
    return dict(upcoming=upcoming, season=season, sims_by_game=sims_by_game, pdf=pdf, tdf=tdf, kick=kick, feat=feat,
                notes=notes, now=now, wx=wx_used, fut=fut, disp=art["disp"], tables=tables)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=8)
    ap.add_argument("--sims", type=int, default=10000)
    ap.add_argument("--min-ev", type=float, default=0.04)
    ap.add_argument("--bankroll", type=float, default=1000)
    ap.add_argument("--qb", nargs="*", default=[])
    ap.add_argument("--now", default=None, help="pretend current UTC time, e.g. 2026-12-20T15:00")
    a = ap.parse_args()
    R = simulate_upcoming(a.days, a.sims, a.now, dict(x.split("=", 1) for x in a.qb))
    if R is None:
        print("no upcoming games in window"); return
    upcoming, sims_by_game, pdf, kick, feat, now = R["upcoming"], R["sims_by_game"], R["pdf"], R["kick"], R["feat"], R["now"]
    season = R["season"]
    print(f"{len(upcoming)} upcoming games, season {season}")
    proj_rows = []
    for gid in upcoming.game_id:
        sims = sims_by_game[gid]
        pl = pdf[pdf.game_id == gid]
        meta = pd.concat([pl[["player_id", "player_display_name", "position", "team"]], kick[kick.game_id == gid].assign(position="K")[["player_id", "player_display_name", "position", "team"]]])
        for r in meta.itertuples(index=False):
            st = sims.get(r.player_id, {})
            for mk in REPORT_MARKETS.get(r.position, []):
                col = MARKETS[mk][1]
                if col not in st or (mk != "anytime_td" and st[col].mean() < 0.3):
                    continue
                x = st[col]
                proj_rows.append(dict(game_id=gid, team=r.team, player=r.player_display_name, player_id=r.player_id, position=r.position,
                                      market=mk, mean=x.mean(), median=np.median(x), p10=np.quantile(x, .1), p90=np.quantile(x, .9),
                                      p_any=np.mean(x >= 1) if mk == "anytime_td" else np.nan))
    proj = pd.DataFrame(proj_rows)
    stamp = now.strftime("%Y%m%d_%H%M")
    proj.to_csv(OUT / f"projections_{stamp}.csv", index=False)
    print(f"projections: {len(proj)} player-markets -> out/projections_{stamp}.csv")
    for n in R["notes"]:
        print("NOTE", n)
    # ---- bet card against posted props
    fprops = PROC.parent / "odds" / "upcoming_props.csv"
    if not fprops.exists():
        print("no data/odds/upcoming_props.csv: run `python src/odds_api.py upcoming` to price bets"); return
    raw = pd.read_csv(fprops)
    gmap = {(g.home_team, g.away_team): g.game_id for g in upcoming.itertuples(index=False)}
    raw["game_id"] = [gmap.get((h, aw)) for h, aw in zip(raw.home, raw.away)]
    raw = raw[raw.game_id.notna()]; raw["snapshot"] = raw.snapshot.astype(str); raw["which"] = "live"
    pv = attach_ids(pair_and_devig(raw), feat[feat.game_id.isin(upcoming.game_id)][["game_id", "player_id", "player_display_name"]])
    pv = consensus(pv[pv.player_id.notna()])
    pv["fair_over_mkt"] = np.where(pv.line == pv.modal_line, pv.fair_over_mkt, pv.fair_over_book)
    cal = pickle.load(open(OUT / "calibration.pkl", "rb")) if (OUT / "calibration.pkl").exists() else None
    bets = []
    for r in pv.itertuples(index=False):
        st = sims_by_game.get(r.game_id, {}).get(r.player_id, {}).get(MARKETS[r.market_key][1])
        if st is None:
            continue
        p_over_m, p_push = float(np.mean(st > r.line)), float(np.mean(st == r.line))
        p_over = p_over_m * 1.0
        if cal is not None:
            from backtest_edges import GROUP, logit
            kind, lr = cal.get(GROUP[r.market_key], (None, None))
            if kind == "blend" and pd.notna(r.fair_over_mkt):
                p_over = lr.predict_proba(np.array([[logit(p_over_m / max(1e-6, 1 - p_push)), logit(r.fair_over_mkt)]]))[0, 1] * (1 - p_push)
            elif kind == "model":
                p_over = lr.predict_proba(np.array([[logit(p_over_m / max(1e-6, 1 - p_push))]]))[0, 1] * (1 - p_push)
        p_under = 1 - p_over - p_push
        for side, p, dec in (("over", p_over, r.dec_over), ("under", p_under, r.dec_under)):
            if pd.isna(dec):
                continue
            ev = p * (dec - 1) - (1 - p - p_push)
            bets.append(dict(game_id=r.game_id, player=r.player, market=r.market_key, line=r.line, side=side, book=r.book,
                             price_dec=round(dec, 3), model_prob=round(p, 4), market_fair_prob=round(r.fair_over_mkt if side == "over" else 1 - r.fair_over_mkt, 4) if pd.notna(r.fair_over_mkt) else np.nan,
                             model_median=float(np.median(st)), ev=round(ev, 4), kelly_stake=round(a.bankroll * kelly(p / (1 - p_push), dec), 2)))
    b = pd.DataFrame(bets)
    if b.empty:
        print("no matched props"); return
    b = b.sort_values("ev", ascending=False).drop_duplicates(["game_id", "player", "market", "line", "side"])  # best book per bet
    rules = json.load(open(OUT / "edge_rules.json")) if (OUT / "edge_rules.json").exists() else None
    if rules:
        ok = pd.Series(False, index=b.index)
        for rule in rules:
            ok |= (b.market == rule["market"]) & (b.side == rule["side"]) & (b.ev >= rule["ev_min"])
        card = b[ok]
    else:
        card = b[b.ev >= a.min_ev]
    card = card.groupby("game_id").head(6)  # cap correlated exposure per game
    card.to_csv(OUT / f"bet_card_{stamp}.csv", index=False)
    b.to_csv(OUT / f"all_priced_props_{stamp}.csv", index=False)
    print(f"bet card: {len(card)} bets -> out/bet_card_{stamp}.csv  (all {len(b)} priced props in all_priced_props_{stamp}.csv)")
    print(card.head(30).to_string(index=False))


if __name__ == "__main__":
    main()
