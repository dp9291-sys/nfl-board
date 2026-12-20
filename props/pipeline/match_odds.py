"""Turn raw Odds API outcome rows into one row per (snapshot, book, market, player, line) with
over/under prices, de-vigged fair probabilities, and nflverse game_id / player_id."""
import numpy as np
import pandas as pd
from rapidfuzz import process, fuzz
from common import RAW, PROC, ODDS_TO_MARKET, norm_name


def american_to_dec(a):
    a = np.asarray(a, dtype=float)
    return np.where(a > 0, 1 + a / 100.0, 1 + 100.0 / np.abs(a))


def name_index():
    p = pd.read_parquet(RAW / "players" / "players.parquet")
    rows = []
    for r in p.itertuples(index=False):
        last = r.last_name or ""
        for first in {r.first_name, r.common_first_name, r.football_name}:
            if isinstance(first, str) and first:
                rows.append((norm_name(f"{first} {last}"), r.gsis_id))
        rows.append((norm_name(r.display_name), r.gsis_id))
    return pd.DataFrame(rows, columns=["nname", "player_id"]).drop_duplicates()


def attach_ids(odds: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """Match player names to ids using only players on the two teams in that game."""
    idx = name_index()
    by_name = idx.groupby("nname").player_id.apply(set).to_dict()
    by_game = feat.groupby("game_id").player_id.apply(set).to_dict()
    names = feat.drop_duplicates("player_id").set_index("player_id").player_display_name.to_dict()
    out = []
    for gid, nm in odds[["game_id", "player"]].drop_duplicates().itertuples(index=False):
        cand = by_game.get(gid, set())
        n = norm_name(nm)
        hits = by_name.get(n, set()) & cand
        pid = next(iter(hits)) if len(hits) == 1 else None
        if pid is None and cand:
            choices = {c: norm_name(names.get(c, "")) for c in cand}
            best = process.extractOne(n, choices, scorer=fuzz.ratio)   # order-sensitive: "James Jordan" is not "Jordan James"
            if best and best[1] >= 88:
                pid = best[2]
        out.append((gid, nm, pid))
    m = pd.DataFrame(out, columns=["game_id", "player", "player_id"])
    return odds.merge(m, on=["game_id", "player"], how="left")


def pair_and_devig(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw["market_key"] = raw.market.map(ODDS_TO_MARKET)
    raw = raw[raw.market_key.notna()]
    raw["dec"] = american_to_dec(raw.price)
    raw["side"] = raw.side.str.lower().map({"over": "over", "under": "under", "yes": "over", "no": "under"})
    raw["line"] = np.where(raw.market_key == "anytime_td", 0.5, raw.line)
    keys = ["game_id", "which", "snapshot", "book", "market_key", "player", "line"]
    piv = raw.pivot_table(index=keys, columns="side", values="dec", aggfunc="first").reset_index()
    piv = piv.rename(columns={"over": "dec_over", "under": "dec_under"})
    if "dec_under" not in piv:
        piv["dec_under"] = np.nan
    io, iu = 1 / piv.dec_over, 1 / piv.dec_under
    both = piv.dec_over.notna() & piv.dec_under.notna()
    piv["overround"] = np.where(both, io + iu - 1, np.nan)
    piv["fair_over_book"] = np.where(both, io / (io + iu), np.nan)
    # one-sided markets (anytime TD 'Yes' only): remove an estimated margin learned from two-sided quotes of the same market
    for mk in piv.market_key.unique():
        m = piv.market_key == mk
        ov = piv.loc[m & both, "overround"].median()
        ov = 0.08 if pd.isna(ov) else ov
        one = m & ~both & piv.dec_over.notna()
        piv.loc[one, "fair_over_book"] = (io[one] / (1 + ov * 1.6)).clip(0.005, 0.99)
    return piv


def consensus(p: pd.DataFrame) -> pd.DataFrame:
    """Market fair probability for each prop = mean of book fair probs at the most common (modal) line."""
    p = p.copy()
    g = ["game_id", "which", "market_key", "player_id"]
    p["n_books_line"] = p.groupby(g + ["line"]).book.transform("nunique")
    modal = p.sort_values("n_books_line", ascending=False).drop_duplicates(g)[g + ["line"]].rename(columns={"line": "modal_line"})
    p = p.merge(modal, on=g, how="left")
    fair = p[p.line == p.modal_line].groupby(g).fair_over_book.mean().rename("fair_over_mkt")
    return p.merge(fair.reset_index(), on=g, how="left")


def load_history(path=None):
    path = path or (PROC.parent / "odds" / "history_props.csv")
    raw = pd.read_csv(path)
    feat = pd.read_parquet(PROC / "features.parquet", columns=["game_id", "player_id", "player_display_name"])
    pv = pair_and_devig(raw)
    pv = attach_ids(pv, feat)
    print(f"matched {pv.player_id.notna().mean():.1%} of {len(pv):,} prop quotes to nflverse players")
    return consensus(pv[pv.player_id.notna()])
