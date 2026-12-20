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


def survival(x: np.ndarray, tail=0.0015):
    """P(X >= k) in basis points for k = lo, lo+1, ...; below lo it is ~1, past the end it is ~0."""
    x = np.round(x).astype(int)
    lo, hi = int(x.min()), int(x.max())
    cnt = np.bincount(x - lo, minlength=hi - lo + 2)
    s = 1.0 - np.concatenate([[0.0], np.cumsum(cnt)[:-1]]) / len(x)
    i0 = max(0, int(np.argmax(s < 0.9995)) - 1)
    above = np.nonzero(s > tail)[0]
    i1 = int(above[-1]) + 2 if len(above) else len(s)
    s = s[i0:min(i1, len(s))]
    return lo + i0, [int(round(v * 10000)) for v in s]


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
    ap.add_argument("--out", nargs="*", default=[], help='players to treat as OUT (late scratches, inactives): "Ollie Gordon II" or "MIA=Ollie Gordon II"')
    ap.add_argument("--wx", default=None, help='JSON file {game_id: {"temp_f":..,"wind_mph":..,"precip":0/1}} used when Open-Meteo is unreachable')
    a = ap.parse_args()
    wx = json.load(open(a.wx)) if a.wx else None
    R = simulate_upcoming(a.days, a.sims, a.now, dict(x.split("=", 1) for x in a.qb), wx, a.out)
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
            mk = {}
            for m in REPORT_MARKETS.get(r.position, []):
                col = MARKETS[m][1]
                x = st.get(r.player_id, {}).get(col)
                if x is None:
                    continue
                if m != "anytime_td" and x.mean() < (0.6 if m in ("rush_yds", "rush_att") else 1.0):
                    continue
                if m == "anytime_td" and np.mean(x >= 1) < 0.03:
                    continue
                lo, s = survival(x)
                mk[m] = {"m": round(float(x.mean()), 2), "md": float(np.median(x)), "q": [float(np.quantile(x, .1)), float(np.quantile(x, .9))], "lo": lo, "s": s}
            if not mk:
                continue
            all_pids.add(r.player_id)
            players.append({"id": r.player_id, "name": r.player_display_name, "team": r.team, "pos": pos,
                            "st": status.get((g.game_id, r.player_id)) if isinstance(status.get((g.game_id, r.player_id)), str) else "", "mk": mk})
        w = R["wx"][g.game_id]
        games.append({"id": g.game_id, "week": int(g.week), "home": g.home_team, "away": g.away_team,
                      "kickoff": pd.Timestamp(g.kick_utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "spread": w["spread"], "total": w["total"],
                      "wx": {k: (None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), 1)) for k, v in w.items() if k in ("temp_f", "wind_mph", "precip", "indoor")},
                      "players": players})
    alts = alt_names(all_pids)
    for g in games:
        for p in g["players"]:
            p["alt"] = alts.get(p["id"], [norm_name(p["name"])])
    bt = json.load(open(OUT / "dash" / "markets.json"))["rows"] if (OUT / "dash" / "markets.json").exists() else []
    pg = pd.read_parquet(ROOT / "data" / "processed" / "games.parquet")
    done = pg[pg.result.notna()]
    data = {
        "v": 1, "model_version": "props-1.0", "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "season": int(R["season"]), "weeks": sorted({g["week"] for g in games}),
        "data_through": str(done.gameday.max()), "calib": platt(), "trust_default": 0.5,
        "tiers": {"A": 0.06, "B": 0.03}, "kelly_cap": 0.015, "backtest": bt, "notes": R["notes"],
        "markets": {k: v[0] for k, v in MARKETS.items()}, "games": games,
    }
    apply_settings(data)
    json.dump(data, open(BOARD / "data.json", "w"), separators=(",", ":"), allow_nan=False)
    lock = json.load(open(BOARD / "lock.json"))
    json.dump(encrypt(data, lock), open(BOARD / "data.enc.json", "w"), separators=(",", ":"))
    n = sum(len(g["players"]) for g in games); nm = sum(len(p["mk"]) for g in games for p in g["players"])
    history_plan()
    print(f"{len(games)} games, {n} players, {nm} player-markets; data.json {os.path.getsize(BOARD / 'data.json') / 1e3:.0f} KB")



def apply_settings(data):
    """Tested settings from the odds backtest (board/settings.json, committed): model+market blend, bet rules, results."""
    f = BOARD / "settings.json"
    if f.exists():
        st = json.load(open(f))
        data.update({k: st[k] for k in ("blend", "rules", "watch", "edge") if k in st})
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
