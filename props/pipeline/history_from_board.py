"""Convert the props board's line-history download (nfl-prop-history-*.json) into data/odds/history_props.csv,
the format backtest_edges.py reads. Usage: python src/history_from_board.py path/to/nfl-prop-history.json [more.json ...]"""
import csv, json, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
TEAMS = {"Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF", "Carolina Panthers": "CAR",
         "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL", "Denver Broncos": "DEN",
         "Detroit Lions": "DET", "Green Bay Packers": "GB", "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
         "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
         "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG", "New York Jets": "NYJ",
         "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA",
         "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS"}


def convert(paths, out=ROOT / "data" / "odds" / "history_props.csv"):
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    for p in paths:
        d = json.load(open(p))
        games = {g[0]: g for g in d["games"]}
        for key, rec in d["snaps"].items():
            if rec.get("none") or key in seen:
                continue
            seen.add(key)
            gid, tier = key.split("|")
            g = games.get(gid)
            if not g:
                continue
            which = rec.get("w", "close")
            for book, mks in rec.get("b", {}).items():
                for mk, outs in mks.items():
                    for player, side, point, price in outs:
                        rows.append(dict(game_id=gid, snapshot=rec.get("t", ""), which=which, event_id=rec.get("id", ""), commence=g[5],
                                         home=g[3], away=g[4], book=book, market=mk, last_update="", player=player, side=side,
                                         line=point, price=price))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["game_id"])
        w.writeheader(); w.writerows(rows)
    print(f"{len(seen)} game pulls -> {len(rows):,} prop outcomes in {out}")


if __name__ == "__main__":
    convert(sys.argv[1:])
