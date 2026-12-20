"""The Odds API client: credit-budgeted historical prop pulls + weekly upcoming pulls.

Runs anywhere with Python 3.9+ and no extra packages. Your key is read from the ODDS_API_KEY
environment variable and is never written to disk or printed.

  export ODDS_API_KEY=...            (Windows PowerShell: $env:ODDS_API_KEY="...")
  python odds_api.py credits                         # show remaining credits (costs 0)
  python odds_api.py plan --budget 60000             # show what a budget buys, spends nothing
  python odds_api.py history --budget 60000          # pull, cheapest-to-most-valuable order, resumable
  python odds_api.py upcoming                        # this week's props + game lines (~180 credits)

Outputs (data/odds/):
  history_props.csv   snapshot, event, book, market, player, side, line, price  (one row per outcome)
  upcoming_props.csv  same format for upcoming games
  upcoming_games.csv  DK/FD spreads, totals, moneylines for upcoming games
Raw JSON responses are cached in data/odds/cache/ so nothing is ever paid for twice.
"""
import argparse
import csv
import datetime as dt
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
ODDS = ROOT / "data" / "odds"
CACHE = ODDS / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
BASE = "https://api.the-odds-api.com/v4"
SPORT = "americanfootball_nfl"
BOOKS = "draftkings,fanduel"

CORE = ["player_pass_yds", "player_rush_yds", "player_reception_yds", "player_receptions", "player_anytime_td"]
EXTRA = ["player_pass_attempts", "player_pass_completions", "player_pass_tds", "player_pass_interceptions",
         "player_rush_attempts", "player_kicking_points"]
ALL_MARKETS = CORE + EXTRA

TEAMS = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF", "Carolina Panthers": "CAR",
    "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL", "Denver Broncos": "DEN",
    "Detroit Lions": "DET", "Green Bay Packers": "GB", "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG", "New York Jets": "NYJ",
    "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA",
    "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS", "Washington Football Team": "WAS",
}

STATE = {"remaining": None, "used_this_run": 0}


def key():
    k = os.environ.get("ODDS_API_KEY")
    if not k:
        sys.exit("Set the ODDS_API_KEY environment variable first (it is never saved or printed).")
    return k


def get(path, params, cache_name=None):
    """GET with on-disk cache. Returns parsed JSON. Tracks credits from response headers."""
    if cache_name:
        cf = CACHE / cache_name
        if cf.exists():
            return json.loads(cf.read_text())
    q = dict(params, apiKey=key())
    url = f"{BASE}{path}?{urllib.parse.urlencode(q)}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                body = json.loads(r.read().decode())
                rem = r.headers.get("x-requests-remaining"); last = r.headers.get("x-requests-last")
                if rem is not None:
                    STATE["remaining"] = float(rem)
                if last is not None:
                    STATE["used_this_run"] += float(last)
                break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(2 + 3 * attempt); continue
            if e.code in (401, 403):
                sys.exit(f"API refused the request ({e.code}). Check the key and that your plan includes historical data.")
            if e.code == 422:
                return None  # e.g. no snapshot / event not found
            raise
    else:
        raise RuntimeError("rate limited repeatedly")
    if cache_name:
        (CACHE / cache_name).write_text(json.dumps(body))
    return body


def credits():
    get("/sports", {})
    return STATE["remaining"]


# --------------------------------------------------------------------------- schedule
def load_schedule():
    """Kickoff times from nflverse (public CSV). Times are US/Eastern."""
    f = ODDS / "games.csv"
    if not f.exists():
        urllib.request.urlretrieve("https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv", f)
    rows = list(csv.DictReader(open(f)))
    out = []
    for r in rows:
        if int(r["season"]) < 2023 or not r["gameday"]:
            continue
        et = dt.datetime.fromisoformat(f"{r['gameday']}T{r['gametime'] or '13:00'}")
        # Eastern -> UTC (EDT until first Sunday in November, EST after)
        nov1 = dt.date(et.year, 11, 1); first_sun = nov1 + dt.timedelta(days=(6 - nov1.weekday()) % 7)
        mar1 = dt.date(et.year, 3, 1); second_sun = mar1 + dt.timedelta(days=(6 - mar1.weekday()) % 7 + 7)
        offset = 4 if second_sun <= et.date() < first_sun else 5
        utc = et + dt.timedelta(hours=offset)
        out.append(dict(game_id=r["game_id"], season=int(r["season"]), week=int(r["week"]), home=r["home_team"].replace("LAR", "LA"),
                        away=r["away_team"].replace("LAR", "LA"), kickoff_utc=utc, played=r["result"] != ""))
    return out


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- historical pulls
def snapshot_times(g, which):
    if which == "close":
        return g["kickoff_utc"] - dt.timedelta(minutes=50)      # after inactives (~90 min) have been absorbed
    return g["kickoff_utc"] - dt.timedelta(hours=44)           # "open": ~2 days before, once props are widely posted


def build_plan(seasons):
    games = [g for g in load_schedule() if g["played"] and g["season"] in seasons and g["kickoff_utc"] >= dt.datetime(2023, 5, 4)]
    games.sort(key=lambda g: (-g["season"], g["kickoff_utc"]))
    tiers = [("A", "close", CORE), ("B", "close", EXTRA), ("C", "open", CORE)]
    plan = []
    for tier, which, markets in tiers:
        for g in games:
            plan.append(dict(tier=tier, which=which, markets=markets, game=g, est_cost=10 * len(markets)))
    return plan


def find_event(g, snap):
    ev = get(f"/historical/sports/{SPORT}/events", {"date": iso(snap)}, cache_name=f"events_{iso(snap)}.json")
    if not ev:
        return None
    for e in ev.get("data", []):
        if TEAMS.get(e["home_team"]) == g["home"] and TEAMS.get(e["away_team"]) == g["away"]:
            return e["id"]
    return None


def flatten(event_json, snapshot, which, g):
    rows = []
    data = event_json.get("data", event_json)
    for b in data.get("bookmakers", []):
        for m in b.get("markets", []):
            for o in m.get("outcomes", []):
                rows.append(dict(game_id=g["game_id"] if g else "", snapshot=snapshot, which=which, event_id=data.get("id"),
                                 commence=data.get("commence_time"), home=TEAMS.get(data.get("home_team"), data.get("home_team")),
                                 away=TEAMS.get(data.get("away_team"), data.get("away_team")), book=b["key"], market=m["key"],
                                 last_update=m.get("last_update"), player=o.get("description"), side=o.get("name"),
                                 line=o.get("point"), price=o.get("price")))
    return rows


def write_rows(path, rows, mode="a"):
    if not rows:
        return
    new = not path.exists() or mode == "w"
    with open(path, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


def history(budget, seasons, reserve, tiers):
    start = credits()
    print(f"credits remaining: {start:,.0f}; this run will spend at most {budget:,.0f} and keep {reserve:,.0f} in reserve")
    plan = [p for p in build_plan(seasons) if p["tier"] in tiers]
    out = ODDS / "history_props.csv"
    done = 0
    for p in plan:
        g, which, markets = p["game"], p["which"], p["markets"]
        snap = snapshot_times(g, which)
        cname = f"odds_{g['game_id']}_{which}_{'-'.join(sorted(markets))}.json"
        if (CACHE / cname).exists():
            continue
        if STATE["used_this_run"] + p["est_cost"] + 2 > budget or (STATE["remaining"] or 0) - p["est_cost"] < reserve:
            print("budget reached; stopping (re-run later to resume)"); break
        eid = find_event(g, snap)
        if not eid:
            (CACHE / cname).write_text("{}"); continue
        body = get(f"/historical/sports/{SPORT}/events/{eid}/odds",
                   {"date": iso(snap), "regions": "us", "markets": ",".join(markets), "bookmakers": BOOKS, "oddsFormat": "american"},
                   cache_name=cname)
        write_rows(out, flatten(body or {}, iso(snap), which, g))
        done += 1
        if done % 25 == 0:
            print(f"  {done} pulls, spent {STATE['used_this_run']:,.0f}, remaining {STATE['remaining']:,.0f}", flush=True)
    # rebuild the CSV from cache so it is always complete and de-duplicated
    rebuild_history()
    print(f"done: {done} new pulls, spent {STATE['used_this_run']:,.0f} credits, remaining {STATE['remaining']:,.0f}")


def rebuild_history():
    games = {g["game_id"]: g for g in load_schedule()}
    rows = []
    for f in sorted(CACHE.glob("odds_*.json")):
        body = json.loads(f.read_text())
        if not body:
            continue
        parts = f.stem.split("_")
        gid = "_".join(parts[1:5]); which = parts[5]
        rows += flatten(body, body.get("timestamp", ""), which, games.get(gid))
    write_rows(ODDS / "history_props.csv", rows, mode="w")


def plan_cmd(budget, seasons):
    plan = build_plan(seasons)
    tot = 0; by = {}
    for p in plan:
        tot += p["est_cost"]; by.setdefault((p["tier"], p["game"]["season"]), [0, 0])
        by[(p["tier"], p["game"]["season"])][0] += 1; by[(p["tier"], p["game"]["season"])][1] += p["est_cost"]
    print("tier  season  pulls  est.credits   (A=close core, B=close extra markets, C=open core for CLV)")
    run = 0
    for (t, s), (n, c) in sorted(by.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        run += c
        flag = "  <- within budget" if run <= budget else ""
        print(f"  {t}   {s}   {n:5d}   {c:9,d}{flag}")
    print(f"total if everything: {tot:,} credits (+ ~1 credit per distinct kickoff time for event lookups)")


# --------------------------------------------------------------------------- upcoming
def upcoming(markets=ALL_MARKETS, hours_ahead=8 * 24):
    now = dt.datetime.now(dt.timezone.utc)
    events = get(f"/sports/{SPORT}/events", {})
    lines = get(f"/sports/{SPORT}/odds", {"regions": "us", "markets": "h2h,spreads,totals", "bookmakers": BOOKS, "oddsFormat": "american"})
    grows = []
    for e in lines or []:
        for b in e.get("bookmakers", []):
            for m in b.get("markets", []):
                for o in m.get("outcomes", []):
                    grows.append(dict(event_id=e["id"], commence=e["commence_time"], home=TEAMS.get(e["home_team"]), away=TEAMS.get(e["away_team"]),
                                      book=b["key"], market=m["key"], side=TEAMS.get(o["name"], o["name"]), line=o.get("point"), price=o["price"]))
    stamp = now.strftime("%Y%m%dT%H%M")
    write_rows(ODDS / "upcoming_games.csv", grows, mode="w")
    prow = []
    for e in events:
        ct = dt.datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
        if not (now <= ct <= now + dt.timedelta(hours=hours_ahead)):
            continue
        body = get(f"/sports/{SPORT}/events/{e['id']}/odds", {"regions": "us", "markets": ",".join(markets), "bookmakers": BOOKS, "oddsFormat": "american"})
        prow += flatten(body or {}, now.isoformat(), "live", None)
    write_rows(ODDS / "upcoming_props.csv", prow, mode="w")
    write_rows(ODDS / f"snap_props_{stamp}.csv", prow, mode="w")   # keep every snapshot for your own CLV tracking
    print(f"{len(prow)} prop outcomes, {len(grows)} game-line outcomes; spent {STATE['used_this_run']:.0f}, remaining {STATE['remaining']:,.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["credits", "plan", "history", "upcoming", "rebuild"])
    ap.add_argument("--budget", type=float, default=0)
    ap.add_argument("--reserve", type=float, default=2000, help="credits to always leave for weekly pulls")
    ap.add_argument("--seasons", type=int, nargs="*", default=[2026, 2025, 2024, 2023])
    ap.add_argument("--tiers", nargs="*", default=["A", "B", "C"])
    a = ap.parse_args()
    if a.cmd == "credits":
        print(f"remaining credits: {credits():,.0f}")
    elif a.cmd == "plan":
        plan_cmd(a.budget, a.seasons)
    elif a.cmd == "history":
        if a.budget <= 0:
            sys.exit("give --budget (max credits this run may spend)")
        history(a.budget, a.seasons, a.reserve, a.tiers)
    elif a.cmd == "upcoming":
        upcoming()
    elif a.cmd == "rebuild":
        rebuild_history()
