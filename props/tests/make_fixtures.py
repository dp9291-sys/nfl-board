# Test fixtures for the props board harness: a THROWAWAY test lock (PIN 2468), plain + encrypted data, fake feeds.
import json, os, base64, hashlib, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pipeline'))
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from build_board import encrypt, BOARD
b = lambda x: base64.b64encode(x).decode()
k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
pk8 = k.private_bytes(serialization.Encoding.DER, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
pub = k.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
salt, iv, it = os.urandom(16), os.urandom(12), 1000
bits = hashlib.pbkdf2_hmac('sha256', b'2468', salt, it, 32)
lock = {"v": 1, "iter": it, "salt": b(salt), "iv": b(iv), "priv": b(AESGCM(bits).encrypt(iv, pk8, None)), "pub": b(pub)}
d = json.load(open(BOARD / 'data.json'))
T = os.path.dirname(os.path.abspath(__file__))
# fake box scores for the board's games so the track record can be graded: most players under their median by 3, every third
# one over by 8, and each game's last listed player missing (didn't play: props void)
_cols = list(d["markets"])
d["results"] = {"cols": _cols, "g": {g["id"]: {p["id"]: [int(p["mk"].get(m, {}).get("md", 0)) + (8 if j % 3 == 2 else -3) for m in _cols]
                                               for j, p in enumerate(g["players"][:-1])} for g in d["games"]}}
json.dump(d, open(f'{T}/data_plain.json', 'w')); json.dump(encrypt(d, lock), open(f'{T}/data_enc.json', 'w'))
TEAMN = {"Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB", "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC", "Los Angeles Rams": "LA", "Los Angeles Chargers": "LAC", "Las Vegas Raiders": "LV", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG", "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "Seattle Seahawks": "SEA", "San Francisco 49ers": "SF", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS"}
NAMES = {v: k for k, v in TEAMN.items()}
evs, odds = [], {}
for i, g in enumerate(d["games"]):
    eid = f"ev{i}"
    evs.append({"id": eid, "sport_key": "americanfootball_nfl", "commence_time": g["kickoff"], "home_team": NAMES[g["home"]], "away_team": NAMES[g["away"]]})
    bks = []
    for bk, po, pu in (("draftkings", -110, -110), ("fanduel", -115, -105), ("betmgm", -120, 100)):
        mks = {}
        for p in g["players"][:12]:
            for mk, dist in p["mk"].items():
                key = d["markets"][mk]
                if mk == "anytime_td":
                    mks.setdefault(key, []).append({"name": "Yes", "description": p["name"], "price": 180})
                else:
                    L = int(dist["md"]) + 0.5
                    o = 150 if (bk == "draftkings" and mk in ("rec_yds", "pass_yds")) else po
                    u = pu
                    if bk == "fanduel" and mk == "rush_yds":
                        o, u = -165, 135   # generous under: should qualify for the tested rushing-yards-under rule
                    mks.setdefault(key, []).extend([{"name": "Over", "description": p["name"], "price": o, "point": L}, {"name": "Under", "description": p["name"], "price": u, "point": L}])
        bks.append({"key": bk, "title": bk, "last_update": "2026-12-20T15:00:00Z", "markets": [{"key": kk, "last_update": "2026-12-20T15:00:00Z", "outcomes": v} for kk, v in mks.items()]})
    odds[eid] = {"id": eid, "commence_time": g["kickoff"], "home_team": NAMES[g["home"]], "away_team": NAMES[g["away"]], "bookmakers": bks}
json.dump(evs, open(f'{T}/events.json', 'w')); json.dump(odds, open(f'{T}/odds.json', 'w'))
json.dump({"v": 1, "games": [["2025_01_DAL_PHI", 2025, 1, "PHI", "DAL", "2025-09-05T00:20:00Z"], ["2025_01_KC_LAC", 2025, 1, "LAC", "KC", "2025-09-06T00:00:00Z"], ["2024_01_BAL_KC", 2024, 1, "KC", "BAL", "2024-09-06T00:20:00Z"]]}, open(f'{T}/history_plan.json', 'w'))
# ESPN injury list: one key skill player Out (team with two games on the board) and one starting QB Out
import datetime as _dt
ESPN_AB = {"LA": "LAR", "WAS": "WSH"}
def _ts(iso, hours):
    return (_dt.datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ") + _dt.timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%MZ")
games = sorted(d["games"], key=lambda g: g["kickoff"])
first = {}
for g in games:
    for t in (g["home"], g["away"]):
        first.setdefault(t, g["id"])
exp, ents, used = {}, [], set()
# prefer a team with two games on the board (tests that a designation covers one game); boards with one game per team
# (e.g. a Tuesday-Wednesday build) fall back to any team
for need_later in (True, False):
    for g in games:
        for t in (g["home"], g["away"]):
            later = [x for x in games if t in (x["home"], x["away"]) and x["kickoff"] > g["kickoff"]]
            # keep the injury case off the first game: the paste test loads that game and needs its rushing-under bets
            if first[t] != g["id"] or (need_later and not later) or exp.get("out_id") or (g is games[0] and len(games) > 1):
                continue
            base = {p["id"]: p for p in g["players"]}
            for oid, sc in sorted(g.get("scn", {}).items(), key=lambda kv: -kv[1]["u"]):
                if sc["team"] != t or oid not in base:
                    continue
                mate = next(((q, m) for q in sc["p"] if q["id"] in base for m in q["mk"] if m in base[q["id"]]["mk"]), None)
                if mate:
                    q, m = mate
                    exp.update(gid=g["id"], later=later[0]["id"] if later else None, team=t, out_id=oid, out_name=sc["name"], mate_id=q["id"], market=m, md=q["mk"][m]["md"])
                    ents.append((t, sc["name"], sc["pos"], _ts(g["kickoff"], -30)))
                    used.add(t)
                    break
for g in games:
    t = g["home"]
    if exp.get("qb_team") or first[t] != g["id"] or {g["home"], g["away"]} & used or not g.get("qb", {}).get(t) or (g is games[0] and len(games) > 1):
        continue
    qb = next(p for p in g["players"] if p["id"] == g["qb"][t])
    exp.update(qb_gid=g["id"], qb_team=t, qb_id=qb["id"])
    ents.append((t, qb["name"], "QB", _ts(g["kickoff"], -20)))
espn = {"timestamp": "2026-12-20T15:00:00Z", "injuries": [{"displayName": t, "injuries": [{"status": "Out", "date": dt, "shortComment": "test",
        "athlete": {"displayName": n, "position": {"abbreviation": pos}, "team": {"abbreviation": ESPN_AB.get(t, t)}}}]} for t, n, pos, dt in ents]}
# game lines (spreads/totals): one game's total has moved 3 points since the build
mv = next(g for g in games[1:] if g["id"] not in {exp.get("gid"), exp.get("later"), exp.get("qb_gid")})
exp["line_gid"] = mv["id"]
gl = [{"id": f"gl{i}", "commence_time": g["kickoff"], "home_team": NAMES[g["home"]], "away_team": NAMES[g["away"]],
       "bookmakers": [{"key": bk, "markets": [
           {"key": "spreads", "outcomes": [{"name": NAMES[g["home"]], "price": -110, "point": -(g["spread"] or 0)}, {"name": NAMES[g["away"]], "price": -110, "point": (g["spread"] or 0)}]},
           {"key": "totals", "outcomes": [{"name": "Over", "price": -110, "point": (g["total"] or 44) + (3 if g is mv else 0)}, {"name": "Under", "price": -110, "point": (g["total"] or 44) + (3 if g is mv else 0)}]}]}
           for bk in ("draftkings", "fanduel")]} for i, g in enumerate(games)]
json.dump(gl, open(f'{T}/gamelines.json', 'w'))
json.dump(espn, open(f'{T}/espn_inj.json', 'w')); json.dump(exp, open(f'{T}/inj_expect.json', 'w'))
print("fixtures ok", len(evs), "injury test:", exp)
