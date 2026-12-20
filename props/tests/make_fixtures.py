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
print("fixtures ok", len(evs))
