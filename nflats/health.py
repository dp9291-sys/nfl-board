"""Model-health facts added to the week file each build (season-to-date record of both bet types, data freshness)."""
import json
import os
import pickle
import numpy as np
import pandas as pd
from . import data, validate as V


def _rec(res):
    res = np.asarray(res, float)
    return {"w": int((res > 0).sum()), "l": int((res < 0).sum()), "p": int((res == 0).sum())}


def season_record(S):
    d, _, _ = pickle.load(open(os.path.join(data.DATA_DIR, "v3_signals.pkl"), "rb"))
    adj = V.oos_adjust(d, ["st_diff"], [S])
    x = d.assign(adj=adj)
    x = x[(x.season == S) & x.result.notna() & x.spread_line.notna() & (x.adj.abs() >= 0.5)]
    res = np.where(x.adj > 0, x.result - x.spread_line, x.spread_line - x.result)
    weeks = {int(w): _rec(res[(x.week == w).values]) for w in sorted(x.week.unique())}
    out = {"spread": {"total": _rec(res), "by_week": weeks, "basis": "special-teams lean 0.5+ at the posted closing line"}}
    # wind unders: outdoor games with 10+ mph game wind (games file, else play-by-play weather)
    g = data.load_games()
    g = g[(g.season == S) & g.total.notna() & g.total_line.notna() & g.roof.isin(["outdoors", "open"])].copy()
    p = os.path.join(data.DATA_DIR, f"pbp_{S}.parquet")
    if os.path.exists(p) and len(g):
        pw = pd.read_parquet(p, columns=["game_id", "wind", "weather"]).groupby("game_id").first()
        g["wind"] = g.wind.fillna(g.game_id.map(pw.wind))
        # nflverse often leaves the wind column empty while its weather text has it ("Wind: NW 12 mph");
        # where both exist they agree within 1 mph ~98% of the time in 2023-26, so fill the gaps from the text
        txt = pw.weather.astype(str).str.extract(r"Wind:\s*[A-Za-z]*\s*(\d+)\s*mph", expand=False).astype(float)
        g["wind"] = g.wind.fillna(g.game_id.map(txt))
    u = g[g.wind >= 10]
    out["under"] = {"total": _rec((u.total_line - u.total).values), "n_games_with_wind_data": int(g.wind.notna().sum()),
                    "basis": "under the closing total in outdoor games with 10+ mph game-time wind"}
    return out


def st_realized(seasons):
    """What special teams actually did in each game, home minus away, in points (net EPA).
    st: the same plays the rating is built from (nflverse special-teams flag: kickoffs, punts, returns, extra points).
    fg: field goals, which that flag leaves out, kept separately so a missed kick is visible."""
    fr = []
    for y in seasons:
        p = os.path.join(data.DATA_DIR, f"pbp_{y}.parquet")
        if os.path.exists(p):
            fr.append(pd.read_parquet(p, columns=["game_id", "home_team", "posteam", "special_teams_play", "play_type", "epa"]))
    if not fr:
        return pd.DataFrame(columns=["st", "fg"])
    pbp = pd.concat(fr, ignore_index=True)
    pbp = pbp[pbp.epa.notna() & pbp.posteam.notna()]
    v = pbp.epa.values * np.where(pbp.posteam.values == pbp.home_team.values, 1.0, -1.0)
    gid = pbp.game_id.values
    st = pd.Series(np.where(pbp.special_teams_play.values == 1, v, 0.0)).groupby(gid).sum()
    fg = pd.Series(np.where(pbp.play_type.values == "field_goal", v, 0.0)).groupby(gid).sum()
    return pd.DataFrame({"st": st, "fg": fg})


def st_read(S, first=2016):
    """Post-game check of the spread rule: on each 0.5+ special-teams lean, did the leaned-to team actually win the
    special-teams plays, and did the bet cover? Separates 'right read, game went elsewhere' from 'wrong read'.
    This season vs the same check on every earlier season since `first` (out-of-sample leans, closing lines)."""
    d, _, _ = pickle.load(open(os.path.join(data.DATA_DIR, "v3_signals.pkl"), "rb"))
    seasons = list(range(first, S + 1))
    x = d.assign(adj=V.oos_adjust(d, ["st_diff"], seasons))
    x = x[x.season.between(first, S) & x.result.notna() & x.spread_line.notna() & (x.adj.abs() >= 0.5)]
    x = x.join(st_realized(seasons), on="game_id")
    x = x[x.st.notna()]
    side = np.sign(x.adj.values)
    right = np.sign(x.st.values) == side
    res = side * (x.result.values - x.spread_line.values)

    def summ(m):
        r = right[m]
        return {"n": int(m.sum()), "right": int(r.sum()), "cover_right": _rec(res[m][r]), "cover_wrong": _rec(res[m][~r])}

    cur = (x.season == S).values
    return {"season": summ(cur), "baseline": summ(~cur), "baseline_seasons": [first, S - 1],
            "basis": "0.5+ leans: did the leaned-to team win net special-teams EPA (kickoffs, punts, returns, extra points)"}


# Spread rule 2000-2012, seasons never used in development (project backtest at closing lines; those seasons are
# not in the build's data, so the figure is fixed here): 1,675 decided bets at 51.7%.
HOLDOUT_BETS, HOLDOUT_HIT = 1675, 0.517
PRIOR_WEIGHT = 300      # the long record counts as ~3 seasons of evidence: markets change and the rule was picked with hindsight
STOP_BELOW = 0.20


def edge_check(S, first=2016, weight=PRIOR_WEIGHT):
    """Bayesian check that replaces the old 'under 51% after 150 bets' stop rule.
    True win rate of the spread rule ~ Beta prior centred on its long-run record (2000-12 holdout + out-of-sample
    2016..S-2 at closing lines) with the weight of `weight` bets, updated with recent results at the posted
    closing line (pushes dropped): last season at half weight, this season at full weight, so a slow fade across
    two seasons still shows. Reports the chance the true rate beats break-even at -110 (52.4%) and -105 (51.2%)."""
    from scipy.stats import beta
    d, _, _ = pickle.load(open(os.path.join(data.DATA_DIR, "v3_signals.pkl"), "rb"))
    seasons = list(range(first, S + 1))
    x = d.assign(adj=V.oos_adjust(d, ["st_diff"], seasons))
    x = x[x.season.between(first, S) & x.result.notna() & x.spread_line.notna() & (x.adj.abs() >= 0.5)]
    res = np.sign(x.adj.values) * (x.result.values - x.spread_line.values)
    sea = x.season.values
    wl = lambda m: (int((res[m] > 0).sum()), int((res[m] < 0).sum()))
    hw, hl = wl(sea <= S - 2)
    n_hist = HOLDOUT_BETS + hw + hl
    m0 = (HOLDOUT_BETS * HOLDOUT_HIT + hw) / n_hist
    a0, b0 = weight * m0, weight * (1 - m0)
    pw, pl = wl(sea == S - 1)
    w, l = wl(sea == S)
    a1, b1 = a0 + 0.5 * pw, b0 + 0.5 * pl          # where things stood before this season
    a, b = a1 + w, b1 + l
    be110, be105 = 110 / 210, 105 / 205
    return {"prior": {"mean": round(m0, 4), "weight": weight, "hist_bets": n_hist, "hist_seasons": f"2000–12, {first}–{str(S - 2)[2:]}"},
            "last_season": {"w": pw, "l": pl, "weight": 0.5}, "season": {"w": w, "l": l}, "post_mean": round(a / (a + b), 4),
            "p_beats_110": round(float(beta.sf(be110, a, b)), 3), "p_beats_105": round(float(beta.sf(be105, a, b)), 3),
            "prior_p110": round(float(beta.sf(be110, a1, b1)), 3), "stop_below": STOP_BELOW,
            "basis": f"chance the spread rule's true win rate beats break-even; long-run record counted as {weight} bets, "
                     "last season at half weight, this season in full, all at the posted closing line"}


def inj_asof(S):
    """Latest week with a published injury report (the file has no timestamps)."""
    p = os.path.join(data.DATA_DIR, f"inj_{S}.parquet")
    if not os.path.exists(p):
        return None
    x = pd.read_parquet(p, columns=["week"])
    return int(x.week.max()) if len(x) else None


def season_games(S, live_from):
    """Every completed game this season: the model's spread pick graded at the posted closing line, and the info
    the page needs to grade wind unders with archived near-kickoff forecasts (outdoor, non-retractable venues)."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from .features import venue_for, RETRACTABLE_HOME
    ET, UTC = ZoneInfo("America/New_York"), ZoneInfo("UTC")
    d, _, _ = pickle.load(open(os.path.join(data.DATA_DIR, "v3_signals.pkl"), "rb"))
    adj = V.oos_adjust(d, ["st_diff"], [S])
    d = d.assign(adj=adj)
    st = d[(d.season == S)].set_index("game_id")
    try:
        real = st_realized([S])
    except Exception:
        real = pd.DataFrame(columns=["st", "fg"])
    g = data.load_games()
    g = g[(g.season == S) & g.result.notna()]
    out = []
    for r in g.sort_values(["week", "gameday", "gametime"]).itertuples():
        a = st.adj.get(r.game_id) if r.game_id in st.index else None
        a = None if a is None or a != a else round(float(a), 2)
        hh, mm = map(int, str(r.gametime).split(":")) if isinstance(r.gametime, str) else (13, 0)
        ko = datetime(r.gameday.year, r.gameday.month, r.gameday.day, hh, mm, tzinfo=ET).astimezone(UTC)
        v = venue_for(r.home_team, r.location, r.stadium, r.roof)
        outdoor = bool(v and v["outdoor"] and r.home_team not in RETRACTABLE_HOME and r.roof == "outdoors")
        rec = {"id": r.game_id, "wk": int(r.week), "h": r.home_team, "a": r.away_team, "hs": int(r.home_score), "as": int(r.away_score),
               "L": None if r.spread_line != r.spread_line else float(r.spread_line), "adj": a,
               "oh": None if r.home_spread_odds != r.home_spread_odds else int(r.home_spread_odds),
               "oa": None if r.away_spread_odds != r.away_spread_odds else int(r.away_spread_odds),
               "T": None if r.total_line != r.total_line else float(r.total_line),
               "ou": None if r.under_odds != r.under_odds else int(r.under_odds),
               "live": r.gameday.strftime("%Y-%m-%d") >= live_from, "ko": ko.strftime("%Y-%m-%dT%H:%M:%SZ")}
        if outdoor:
            rec["lat"], rec["lon"] = round(v["lat"], 3), round(v["lon"], 3)
        if r.game_id in real.index:
            rec["st"], rec["fg"] = round(float(real.at[r.game_id, "st"]), 2), round(float(real.at[r.game_id, "fg"]), 2)
        out.append(rec)
    return out


def enrich(path):
    wk = json.load(open(path))
    S = int(wk["season"])
    from .version import FROZEN
    h = {"season_to_date": season_record(S), "injury_report_week": inj_asof(S), "season_games": season_games(S, FROZEN),
         "live_from": FROZEN}
    try:
        h["st_read"] = st_read(S)
    except Exception as e:  # the tracker is explanatory; never let it drop the rest of the health facts
        h["st_read"] = {"error": f"{e.__class__.__name__}: {e}"}
    try:
        h["edge_check"] = edge_check(S)
    except Exception as e:
        h["edge_check"] = {"error": f"{e.__class__.__name__}: {e}"}
    wk["health"] = h
    json.dump(wk, open(path, "w"), separators=(",", ":"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return h
