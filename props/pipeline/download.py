"""Download nflverse data releases (public, no key). Usage: python src/download.py [first_season] [last_season]"""
import sys, os, urllib.request, pathlib
BASE = "https://github.com/nflverse/nflverse-data/releases/download"
RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
args = [a for a in sys.argv[1:] if not a.startswith("--")]
REFRESH = "--refresh" in sys.argv          # re-download the latest season + schedules/players (weekly runs)
first, last = (int(args[0]), int(args[1])) if len(args) > 1 else (2018, 2026)
per_season = {
    "pbp": "play_by_play_{s}.parquet",
    "stats_player": "stats_player_week_{s}.parquet",
    "injuries": "injuries_{s}.parquet",
    "snap_counts": "snap_counts_{s}.parquet",
    "weekly_rosters": "roster_weekly_{s}.parquet",
    "depth_charts": "depth_charts_{s}.parquet",
}
single = {"schedules": "games.parquet", "players": "players.parquet"}
# matchup data: FTN charting (blitzers per play, 2022 on) and PFR weekly defender coverage stats (targets/yards/TDs allowed)
matchup = {"ftn_charting": ("ftn_charting_{s}.parquet", 2022), "pfr_advstats": ("advstats_week_def_{s}.parquet", 2018)}
# touchdown model inputs: PFR weekly rushing/receiving advanced stats, and Next Gen Stats (one file per stat type, all seasons)
weekly_adv = {"pfr_advstats": [("advstats_week_rush_{s}.parquet", 2018), ("advstats_week_rec_{s}.parquet", 2018)]}
ngs = ["ngs_rushing.parquet", "ngs_receiving.parquet"]
def get(url, dest, force=False):
    if dest.exists() and dest.stat().st_size > 0 and not force: return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(url, dest); return "ok"
    except Exception as e:
        return f"FAIL {e}"
for rel, pat in per_season.items():
    for s in range(first, last + 1):
        f = pat.format(s=s); print(rel, s, get(f"{BASE}/{rel}/{f}", RAW / rel / f, force=REFRESH and s == last), flush=True)
for rel, f in single.items():
    print(rel, get(f"{BASE}/{rel}/{f}", RAW / rel / f, force=REFRESH), flush=True)
for rel, (pat, since) in matchup.items():
    for s in range(max(first, since), last + 1):
        f = pat.format(s=s); print(rel, s, get(f"{BASE}/{rel}/{f}", RAW / rel / f, force=REFRESH and s == last), flush=True)
for rel, pats in weekly_adv.items():
    for pat, since in pats:
        for s in range(max(first, since), last + 1):
            f = pat.format(s=s); print(rel, s, get(f"{BASE}/{rel}/{f}", RAW / rel / f, force=REFRESH and s == last), flush=True)
for f in ngs:
    print("nextgen_stats", get(f"{BASE}/nextgen_stats/{f}", RAW / "nextgen_stats" / f, force=REFRESH), flush=True)
