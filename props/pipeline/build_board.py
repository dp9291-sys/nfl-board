"""Build the props board data file from fresh simulations of upcoming games.

  python src/build_board.py --days 8 --sims 10000
Writes board/data.json (plain, for the Claude artifact) and board/data.enc.json (encrypted with the
board's public key in board/lock.json, for the GitHub Pages copy: unlocked in the browser with your PIN).

Each player-market carries its full simulated distribution as P(X >= k) for every integer k in range, so the page
can price ANY posted line (half or whole number, with pushes) without re-simulating.
"""
import argparse
import base64
import datetime as dt
import glob
import json
import os
import re
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from common import ROOT, OUT, MARKETS, RAW, norm_name
from run_week import simulate_upcoming, REPORT_MARKETS

BOARD = ROOT / "board"
BOARD.mkdir(exist_ok=True)
GROUP = {"pass_yds": "yards", "rush_yds": "yards", "rec_yds": "yards", "receptions": "count", "pass_att": "count",
         "pass_cmp": "count", "rush_att": "count", "pass_tds": "td", "pass_int": "td", "anytime_td": "td", "kick_pts": "count"}


def survival(x: np.ndarray, tail=0.0015, head=0.9995):
    """P(X >= k) in basis points for k = lo, lo+1, ...; below lo it is ~1, past the end it is ~0."""
    x = np.round(x).astype(int)
    lo, hi = int(x.min()), int(x.max())
    cnt = np.bincount(x - lo, minlength=hi - lo + 2)
    s = 1.0 - np.concatenate([[0.0], np.cumsum(cnt)[:-1]]) / len(x)
    i0 = max(0, int(np.argmax(s < head)) - 1)
    above = np.nonzero(s > tail)[0]
    i1 = int(above[-1]) + 2 if len(above) else len(s)
    s = s[i0:min(i1, len(s))]
    return lo + i0, [int(round(v * 10000)) for v in s]


def player_markets(sims_p: dict, position: str, tail=0.0015, head=0.9995) -> dict:
    """Board markets for one player from his simulated stats (same filters as the main board)."""
    mk = {}
    for m in REPORT_MARKETS.get(position, []):
        x = sims_p.get(MARKETS[m][1])
        if x is None:
            continue
        if m != "anytime_td" and x.mean() < (0.6 if m in ("rush_yds", "rush_att") else 1.0):
            continue
        if m == "anytime_td" and np.mean(x >= 1) < 0.03:
            continue
        lo, sv = survival(x, tail, head)
        mk[m] = {"m": round(float(x.mean()), 2), "md": float(np.median(x)), "q": [float(np.quantile(x, .1)), float(np.quantile(x, .9))], "lo": lo, "s": sv}
    return mk


SKILL = ("RB", "FB", "WR", "TE")
_MIN_MOVE = {"yds": 2.0, "count": 0.25, "td": 0.02}
_NEW_MIN = {"rush_yds": 15, "rec_yds": 15, "receptions": 1.5, "rush_att": 3, "anytime_td": 0.15}


def _moved(m, new, old):
    """A real change, not simulation noise: at least 5% and a market-sized absolute amount."""
    kind = "yds" if m.endswith("_yds") or m == "kick_pts" else "td" if m in ("anytime_td", "pass_tds", "pass_int") else "count"
    d = abs(new - old)
    return d >= _MIN_MOVE[kind] and d >= 0.05 * max(abs(old), 1e-9)


def injury_scenarios(R, g, base_players, sims, listed):
    """'Player X out' versions of a game, for the board's Refresh injuries button.
    For each skill player whose absence matters (top usage on his team, or on this week's injury report), his targets,
    carries and TD weight are shared out among his skill-position teammates in proportion to their own shares, and the
    game is simulated again. Only teammates whose projections change are stored; the page swaps them in when a live
    report lists the player Out or Doubtful."""
    from run_week import simulate_game
    import zlib
    gid = g.game_id
    pl = R["pdf"][R["pdf"].game_id == gid].copy()
    kick = R["kick"][R["kick"].game_id == gid]
    tr = R["tdf"][R["tdf"].game_id == gid]
    base = {p["id"]: p for p in base_players}
    pl["u"] = pl.m_tgt.fillna(0).clip(lower=0) + pl.m_carry.fillna(0).clip(lower=0)
    out = {}
    for team, t in pl.groupby("team"):
        t = t[t.position.isin(SKILL)]
        top = t[(t.m_tgt >= 0.10) | (t.m_carry >= 0.20)].sort_values("u", ascending=False).head(4)
        inj = t[t.player_id.isin(listed)].sort_values("u", ascending=False)
        cand = pd.concat([top, inj]).drop_duplicates("player_id")
        cand = cand[cand.u >= 0.05].head(6)
        for o in cand.itertuples(index=False):
            x = pl[pl.player_id != o.player_id].copy()
            mate = (x.team == team) & x.position.isin(SKILL)
            for col, cap in (("m_tgt", 0.6), ("m_carry", 0.95), ("m_rectd", None), ("m_rushtd", None)):
                v = getattr(o, col)
                v = 0.0 if pd.isna(v) else max(0.0, float(v))
                w = x.loc[mate, col].fillna(0).clip(lower=0)
                if v <= 0 or w.sum() <= 0:
                    continue
                nv = w + v * w / w.sum()
                x.loc[mate, col] = nv.clip(upper=cap) if cap else nv
            sim = simulate_game(tr, x, kick, R["disp"], R["tables"], n_sims=sims, seed=zlib.crc32(gid.encode()))
            changed = []
            meta = x[x.team == team]
            for r in meta.itertuples(index=False):
                if r.position == "QB" and r.is_starter_qb != 1:
                    continue
                mk = player_markets(sim.get(r.player_id, {}), r.position, tail=0.01, head=0.99)
                b = base.get(r.player_id)
                if not mk:
                    continue
                bm = b["mk"] if b else {}
                # only markets that really moved (the page lays these over the base projections), plus new markets with real volume
                mk = {m: v for m, v in mk.items() if (_moved(m, v["m"], bm[m]["m"]) if m in bm else v["m"] >= _NEW_MIN.get(m, 9e9))}
                if mk:
                    changed.append({"id": r.player_id, "name": r.player_display_name, "team": team,
                                    "pos": "RB" if r.position == "FB" else r.position, "mk": mk})
            out[o.player_id] = {"name": o.player_display_name, "team": team, "pos": "RB" if o.position == "FB" else o.position,
                                "u": round(float(o.u), 3), "p": changed}
    return out


def platt():
    fs = sorted(glob.glob(str(OUT / "proj_backtest_*.parquet")))
    d = pd.concat([pd.read_parquet(f) for f in fs]).dropna(subset=["p_over_syn"])
    out = {}
    for g, x in d.assign(grp=d.market.map(GROUP)).groupby("grp"):
        p = np.clip(x.p_over_syn.to_numpy(), 1e-4, 1 - 1e-4)
        lr = LogisticRegression(C=10).fit(np.log(p / (1 - p)).reshape(-1, 1), (x.actual > x.syn_line).astype(int))
        out[g] = [round(float(lr.coef_[0][0]), 4), round(float(lr.intercept_[0]), 4)]
    return out


def alt_names(pids):
    p = pd.read_parquet(RAW / "players" / "players.parquet").set_index("gsis_id")
    out = {}
    for pid in pids:
        if pid not in p.index:
            continue
        r = p.loc[pid]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        v = {norm_name(r.display_name)}
        for f in (r.first_name, r.common_first_name, r.football_name):
            if isinstance(f, str) and f:
                v.add(norm_name(f"{f} {r.last_name}"))
        out[pid] = sorted(v)
    return out


def encrypt(obj, lock):
    from cryptography.hazmat.primitives import serialization, hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    pub = serialization.load_der_public_key(base64.b64decode(lock["pub"]))
    key, iv = os.urandom(32), os.urandom(12)
    ct = AESGCM(key).encrypt(iv, json.dumps(obj, separators=(",", ":")).encode(), None)
    wk = pub.encrypt(key, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    b = lambda x: base64.b64encode(x).decode()
    return {"lock": {k: lock[k] for k in ("iter", "salt", "iv", "priv")}, "enc": {"wk": b(wk), "iv": b(iv), "ct": b(ct)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=8)
    ap.add_argument("--sims", type=int, default=10000)
    ap.add_argument("--now", default=None)
    ap.add_argument("--qb", nargs="*", default=[])
    ap.add_argument("--no-live-cal", action="store_true", help="don't apply the live rushing correction from out/qa_parity.json")
    ap.add_argument("--scn-sims", type=int, default=4000, help="simulations per 'player out' scenario (0 = none)")
    ap.add_argument("--out", nargs="*", default=[], help='players to treat as OUT (late scratches, inactives): "Ollie Gordon II" or "MIA=Ollie Gordon II"')
    ap.add_argument("--wx", default=None, help='JSON file {game_id: {"temp_f":..,"wind_mph":..,"precip":0/1}} used when Open-Meteo is unreachable')
    a = ap.parse_args()
    wx = json.load(open(a.wx)) if a.wx else None
    cal = None
    pj = OUT / "qa_parity.json"
    if not a.no_live_cal and pj.exists():
        par = json.load(open(pj))
        if par.get("status") == "OK" and par.get("rush_cal"):
            cal = {"carry": float(par["rush_cal"]["carry"]), "gap": par["rush_cal"]["gap"], "weeks": par["weeks"], "n": par["rush_cal"]["n"],
                   "held_out": par["rush_cal"]["held_out"].get("rush_yds")}
            print(f"live rushing correction: carry shares x{cal['carry']:.4f} (rush-attempt gap {cal['gap']} over replayed weeks {cal['weeks']})")
    R = simulate_upcoming(a.days, a.sims, a.now, dict(x.split("=", 1) for x in a.qb), wx, a.out, live_cal=cal)
    if R is None:
        raise SystemExit("no upcoming games in window")
    up, sims, pdf, kick, fut = R["upcoming"], R["sims_by_game"], R["pdf"], R["kick"], R["fut"]
    # keyed by game: a player has a row per upcoming game, and next week's (no report yet) must not overwrite this week's
    status = {(g, p): s for g, p, s in zip(fut.game_id, fut.player_id, fut.report_status)} if "report_status" in fut else {}
    games = []
    all_pids = set()
    for g in up.sort_values("kick_utc").itertuples(index=False):
        st = sims[g.game_id]
        pl = pdf[pdf.game_id == g.game_id]
        meta = pd.concat([pl[["player_id", "player_display_name", "position", "team", "is_starter_qb"]],
                          kick[kick.game_id == g.game_id].assign(position="K", is_starter_qb=0)[["player_id", "player_display_name", "position", "team", "is_starter_qb"]]])
        players = []
        for r in meta.itertuples(index=False):
            if r.position == "QB" and r.is_starter_qb != 1:
                continue
            pos = "RB" if r.position == "FB" else r.position
            mk = player_markets(st.get(r.player_id, {}), r.position)
            if not mk:
                continue
            all_pids.add(r.player_id)
            players.append({"id": r.player_id, "name": r.player_display_name, "team": r.team, "pos": pos,
                            "st": status.get((g.game_id, r.player_id)) if isinstance(status.get((g.game_id, r.player_id)), str) else "", "mk": mk})
        w = R["wx"][g.game_id]
        fg = R["fut"][R["fut"].game_id == g.game_id]
        listed = set(fg[fg.report_status.notna() | fg.practice_status.notna()].player_id) if "practice_status" in fg else set()
        scn = injury_scenarios(R, g, players, a.scn_sims, listed) if a.scn_sims > 0 else {}
        for sc in scn.values():
            all_pids.update(p["id"] for p in sc["p"])
        games.append({"id": g.game_id, "week": int(g.week), "home": g.home_team, "away": g.away_team,
                      "kickoff": pd.Timestamp(g.kick_utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "spread": w["spread"], "total": w["total"],
                      "wx": {k: (None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), 1)) for k, v in w.items() if k in ("temp_f", "wind_mph", "precip", "indoor")},
                      "players": players, "scn": scn,
                      "qb": {t: next((p["id"] for p in players if p["team"] == t and p["pos"] == "QB"), None) for t in (g.home_team, g.away_team)}})
    tdcal = td_calibration()
    apply_td_calibration(games, tdcal, R.get("feat"), season_scoring(int(R["season"])))
    alts = alt_names(all_pids)
    for g in games:
        for p in g["players"] + [q for sc in g["scn"].values() for q in sc["p"]]:
            p["alt"] = alts.get(p["id"], [norm_name(p["name"])])
    bt = json.load(open(OUT / "dash" / "markets.json"))["rows"] if (OUT / "dash" / "markets.json").exists() else []
    pg = pd.read_parquet(ROOT / "data" / "processed" / "games.parquet")
    done = pg[pg.result.notna()]
    data = {
        "v": 1, "model_version": "props-1.0", "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "season": int(R["season"]), "weeks": sorted({g["week"] for g in games}),
        "data_through": str(done.gameday.max()), "calib": platt(), "trust_default": 0.5,
        "tiers": {"A": 0.06, "B": 0.03}, "kelly_cap": 0.015, "backtest": bt, "notes": R["notes"],
        "markets": {k: v[0] for k, v in MARKETS.items()}, "games": games, "live_cal": cal,
        "results": recent_results(int(R["season"])), "td_cal": tdcal,
    }
    apply_settings(data)
    json.dump(data, open(BOARD / "data.json", "w"), separators=(",", ":"), allow_nan=False)
    lock = json.load(open(BOARD / "lock.json"))
    json.dump(encrypt(data, lock), open(BOARD / "data.enc.json", "w"), separators=(",", ":"))
    n = sum(len(g["players"]) for g in games); nm = sum(len(p["mk"]) for g in games for p in g["players"])
    history_plan()
    print(f"{len(games)} games, {n} players, {nm} player-markets; data.json {os.path.getsize(BOARD / 'data.json') / 1e3:.0f} KB")



def td_calibration():
    """Anytime-TD calibration: the simulator's chances run high for likely scorers (when it said 55%+, players scored
    about 45%), so the board maps them through a logistic fit per position on the walk-forward backtest (every
    prediction there was made by models fit only on earlier seasons): logit(chance) = a * logit(raw) + b.
    Dec 24 2026 walk-forward test 2023-2026: log loss 0.5315 vs 0.5329 for the isotonic fit used before; adding
    touchdown-opportunity, Next Gen Stats, PFR and team features on top did not help (0.5313-0.5330), and the books'
    own chance stayed ahead (0.5256 on priced player-games). Returns {pos: [a, b]}."""
    from sklearn.linear_model import LogisticRegression
    fs = sorted(glob.glob(str(OUT / "proj_backtest_*.parquet")))
    if not fs:
        return {}
    d = pd.concat([pd.read_parquet(f, columns=["market", "position", "mean", "actual"]) for f in fs])
    d = d[(d.market == "anytime_td") & d.actual.notna()]
    out = {}
    for pos, x in d.assign(pos=d.position.replace({"FB": "RB"})).groupby("pos"):
        if len(x) < 500 or pos not in ("QB", "RB", "WR", "TE"):
            continue
        p = x["mean"].clip(1e-4, 1 - 1e-4)
        lr = LogisticRegression(C=100).fit(np.log(p / (1 - p)).to_numpy().reshape(-1, 1), (x.actual > 0).astype(float))
        out[pos] = [round(float(lr.coef_[0][0]), 4), round(float(lr.intercept_[0]), 4)]
    return out


def _cal_p(cal, pos, p):
    c = cal.get(pos)
    if not c:
        return p
    p = min(max(p, 1e-4), 1 - 1e-4)
    return float(1 / (1 + np.exp(-(c[0] * np.log(p / (1 - p)) + c[1]))))


def season_scoring(season):
    """This season's games played and games with a touchdown, per player, from completed games."""
    pg = pd.read_parquet(ROOT / "data" / "processed" / "player_games.parquet", columns=["season", "season_type", "player_id", "anytime_td", "snaps"])
    x = pg[(pg.season == season) & (pg.season_type == "REG")]
    x = x[(x.snaps.fillna(0) > 0) | x.anytime_td.notna()]
    g = x.groupby("player_id").agg(gp=("anytime_td", "size"), sc=("anytime_td", lambda v: int((v.fillna(0) > 0).sum())))
    return {k: [int(r.gp), int(r.sc)] for k, r in g.iterrows()}


def apply_td_calibration(games, cal, feat, scoring=None):
    """Rescale every anytime-TD distribution so P(1+ TD) is the calibrated chance (2+ TDs keep their share of it) and
    attach the touchdown drivers the board's TD section shows."""
    fx = feat.set_index(["game_id", "player_id"]) if feat is not None else None
    def col(r, c):
        v = r.get(c) if r is not None else None
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)
    for g in games:
        for p in g["players"] + [q for sc in g["scn"].values() for q in sc["p"]]:
            d = p["mk"].get("anytime_td")
            if not d or len(d["s"]) < 2:
                continue
            raw = d["s"][1] / 1e4 if d["lo"] == 0 else d["s"][0] / 1e4
            cp = _cal_p(cal, p["pos"], raw)
            k = cp / raw if raw > 0 else 1.0
            i1 = 1 if d["lo"] == 0 else 0
            d["s"] = d["s"][:i1] + [int(round(min(1e4, v * k))) for v in d["s"][i1:]]
            d["m"] = round(d["m"] * k, 3)
            r = fx.loc[(g["id"], p["id"])] if fx is not None and (g["id"], p["id"]) in fx.index else None
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            n_season, snap, q = col(r, "n_prev_season"), col(r, "p_snap_pct"), p.get("st") == "Questionable"
            rel = "L" if q or (n_season is not None and n_season < 2) or (snap is not None and snap < 0.3) else \
                  "H" if (n_season or 0) >= 4 and (snap or 0) >= 0.5 else "M"
            p["td"] = {"raw": round(raw, 4), "p": round(cp, 4), "rel": rel, "rz": col(r, "n_rz_tgt_share"), "gl": col(r, "n_gl_carry_share"),
                       "xtd": col(r, "xtd_pg"), "tdpg": col(r, "td_pg"), "i5": col(r, "i5_share"), "i10": col(r, "i10_share"),
                       "ss": (scoring or {}).get(p["id"]),
                       "itt": col(r, "itt"), "orz": col(r, "opp_def_rz_td_rate"), "trz": col(r, "tm_rz_td_rate"),
                       "cov": col(r, "cov_td_rel"), "be": col(r, "blitz_edge") if p["pos"] == "QB" else None}


def recent_results(season, weeks_back=4):
    """Box-score values for the season's completed games in the last few weeks, so the board can grade the picks it tracked.
    {"cols": [market keys], "g": {game_id: {player_id: [value per market]}}}. A player appears if he took a snap or recorded a stat;
    a player missing from a completed game didn't play (books void those props)."""
    pg = pd.read_parquet(ROOT / "data" / "processed" / "player_games.parquet")
    x = pg[(pg.season == season) & (pg.season_type == "REG") & pg.game_id.notna()]
    if x.empty:
        return {"cols": list(MARKETS), "g": {}}
    x = x[x.week >= x.week.max() - (weeks_back - 1)]
    stat = [MARKETS[k][1] for k in MARKETS]
    act = x[stat].fillna(0).abs().sum(axis=1) > 0
    played = act | (x.snaps.fillna(0) > 0) if "snaps" in x else act
    x = x[played]
    out = {}
    for r in x.itertuples(index=False):
        vals = [float(getattr(r, c)) if pd.notna(getattr(r, c)) else 0.0 for c in stat]
        out.setdefault(r.game_id, {})[r.player_id] = [int(v) if float(v).is_integer() else v for v in vals]
    return {"cols": list(MARKETS), "g": out}


def apply_settings(data):
    """Tested settings from the odds backtest (board/settings.json, committed): model+market blend, bet rules, results."""
    f = BOARD / "settings.json"
    if f.exists():
        st = json.load(open(f))
        data.update({k: st[k] for k in ("blend", "rules", "watch", "edge", "exposure") if k in st})
        data["trust_default"] = 1.0
        data["model_version"] = st.get("version", data["model_version"])
    return data


def history_plan():
    """Games since historical props began (May 2023) for the in-browser history pull."""
    g = pd.read_parquet(ROOT / "data" / "processed" / "games.parquet")
    g = g[(g.season >= 2023)].copy()
    g["kick_utc"] = g.kickoff.dt.tz_localize("US/Eastern", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    g = g[g.kick_utc.notna()]
    rows = [[r.game_id, int(r.season), int(r.week), r.home_team, r.away_team, r.kick_utc.strftime("%Y-%m-%dT%H:%M:%SZ")]
            for r in g.sort_values("kick_utc").itertuples(index=False)]
    json.dump({"v": 1, "games": rows}, open(BOARD / "history_plan.json", "w"), separators=(",", ":"))
    return len(rows)


if __name__ == "__main__":
    main()
