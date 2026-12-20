"""Shared paths, constants and helpers."""
import pathlib, re
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "out"
for d in (PROC, OUT):
    d.mkdir(parents=True, exist_ok=True)

FIRST_SEASON = 2018
POINTS_PER_WIN = 36.0          # ~36 points of margin per win (pythagorean slope), used for the WAR proxy

# Prop markets handled by the model. key -> (Odds API market key, stat column)
MARKETS = {
    "pass_yds":   ("player_pass_yds", "passing_yards"),
    "pass_att":   ("player_pass_attempts", "attempts"),
    "pass_cmp":   ("player_pass_completions", "completions"),
    "pass_tds":   ("player_pass_tds", "passing_tds"),
    "pass_int":   ("player_pass_interceptions", "passing_interceptions"),
    "rush_yds":   ("player_rush_yds", "rushing_yards"),
    "rush_att":   ("player_rush_attempts", "carries"),
    "rec_yds":    ("player_reception_yds", "receiving_yards"),
    "receptions": ("player_receptions", "receptions"),
    "anytime_td": ("player_anytime_td", "anytime_td"),
    "kick_pts":   ("player_kicking_points", "kicking_points"),
}
ODDS_TO_MARKET = {v[0]: k for k, v in MARKETS.items()}

TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA", "WSH": "WAS", "JAC": "JAX"}


def fix_team(s):
    return s.replace(TEAM_FIX) if isinstance(s, pd.Series) else TEAM_FIX.get(s, s)


def norm_name(n: str) -> str:
    """Normalise player names for matching odds feeds to nflverse ids."""
    if not isinstance(n, str):
        return ""
    n = re.sub(r"\(.*?\)", " ", n)          # books add team tags to shared names: "Lamar Jackson (BAL)"
    n = n.lower().replace(".", "").replace("'", "").replace("\u2019", "").replace("-", " ")
    n = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", n)
    return re.sub(r"\s+", " ", n).strip()


def parse_weather(w: str):
    """Parse nflverse pbp weather strings -> (temp_f, wind_mph, precip_flag)."""
    if not isinstance(w, str):
        return np.nan, np.nan, np.nan
    t = re.search(r"Temp:\s*(-?\d+)", w)
    wd = re.search(r"Wind:\s*[A-Za-z]*\s*(\d+)", w)
    precip = 1.0 if re.search(r"rain|snow|shower|drizzle|sleet|flurr|storm", w, re.I) else 0.0
    return (float(t.group(1)) if t else np.nan, float(wd.group(1)) if wd else np.nan, precip)


def ewm_shift(g: pd.Series, halflife: float) -> pd.Series:
    """Exponentially weighted mean of PRIOR observations only (no leakage)."""
    return g.shift(1).ewm(halflife=halflife, ignore_na=True).mean()


def ewm_sum_shift(g: pd.Series, halflife: float) -> pd.Series:
    """Exponentially decayed SUM of prior observations (used for volume-weighted ratios)."""
    alpha = 1 - 0.5 ** (1 / halflife)
    x = g.shift(1).fillna(0.0).to_numpy()
    out = np.empty_like(x, dtype=float)
    acc = 0.0
    for i, v in enumerate(x):
        acc = acc * (1 - alpha) + v
        out[i] = acc
    return pd.Series(out, index=g.index)


def implied_team_totals(spread_home: pd.Series, total: pd.Series):
    """nflverse spread_line is home margin (positive = home favoured)."""
    home = (total + spread_home) / 2
    away = (total - spread_home) / 2
    return home, away
