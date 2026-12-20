"""List upcoming games that need a weather forecast (not a dome / closed roof), for the refresh session's
AccuWeather step. Prints JSON lines: game_id, home team, stadium, city lat/lon, kickoff (UTC and stadium-local hour).
Run after build_base.py. Usage: python pipeline/upcoming_outdoor.py [days]"""
import json, sys
import pandas as pd
from common import PROC
from stadiums import STADIUMS
days = float(sys.argv[1]) if len(sys.argv) > 1 else 8
g = pd.read_parquet(PROC / "games.parquet")
g["kick_utc"] = g.kickoff.dt.tz_localize("US/Eastern", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC").dt.tz_localize(None)
now = pd.Timestamp.now('UTC').tz_localize(None)
up = g[g.result.isna() & (g.kick_utc >= now) & (g.kick_utc <= now + pd.Timedelta(days=days))]
for r in up.itertuples(index=False):
    lat, lon, roof = STADIUMS.get(r.home_team, (None, None, "outdoor"))
    if r.roof in ("dome", "closed") or roof == "dome":
        continue
    print(json.dumps({"game_id": r.game_id, "home": r.home_team, "stadium": r.stadium, "lat": lat, "lon": lon, "roof": roof,
                      "kickoff_utc": r.kick_utc.strftime("%Y-%m-%dT%H:%MZ"), "kickoff_et": r.kickoff.strftime("%a %Y-%m-%d %H:%M")}))
