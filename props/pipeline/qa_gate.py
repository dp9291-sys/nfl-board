"""Automatic QA gate for every board refresh. Two commands, each well under 10 minutes:

  python pipeline/qa_gate.py leak     # truncation leak test -> out/qa_leak.json            (exit 1 on a leak)
  python pipeline/qa_gate.py parity   # replay the last fully graded week the way the live board builds it -> out/qa_parity.json
  python pipeline/qa_gate.py check    # board integrity + projections vs results -> out/qa_report.json,
                                      # report card written into board/data.json (+ re-encrypted)   (exit 1 on any FAIL)

FAIL blocks the update (the boards keep their previous data). WARN is reported on the board and in the run report.
Run `leak` after features.py and `check` after build_board.py."""
import json, pathlib, shutil, sys, tempfile, warnings
from datetime import datetime, timezone

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from common import OUT, PROC, RAW, ROOT

BOARD = ROOT / "board"
MARKETS = ["pass_yds", "pass_att", "pass_cmp", "pass_tds", "pass_int", "rush_yds", "rush_att", "receptions", "rec_yds", "anytime_td", "kick_pts"]
BET_MARKETS = ["rush_yds", "rec_yds", "receptions"]      # the markets the board's rules and watch list use


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- leak test
def leak():
    """Rebuild player and team features twice, once from all data and once from data before a cutoff 3 weeks before
    the latest completed game. Every feature of every row before the cutoff must be identical: any difference means a
    feature used information from after the game (the Dec 2026 leak inflated tier A from +10.1% to +13.2%)."""
    import features
    games = pd.read_parquet(PROC / "games.parquet")
    played = pd.read_parquet(PROC / "player_games.parquet", columns=["kickoff"]).kickoff   # completed games only
    cut = played.max() - pd.Timedelta(days=21)
    res = {"ran": now_iso(), "cutoff": str(cut)}
    with tempfile.TemporaryDirectory() as tmp:
        out = {}
        for tag, cutoff in (("full", None), ("trunc", cut)):
            d = pathlib.Path(tmp) / tag; d.mkdir()
            for f in ["player_games", "team_games", "plays", "activity", "games"]:
                df = pd.read_parquet(PROC / f"{f}.parquet")
                if cutoff is not None:
                    if "kickoff" in df:
                        df = df[df.kickoff < cutoff]
                    else:
                        df = df[df.game_id.isin(set(games[games.kickoff < cutoff].game_id))]
                df.to_parquet(d / f"{f}.parquet")
            features.PROC = d
            out[tag] = features.build()
        features.PROC = PROC
    bad = []
    for i, key in ((0, ["game_id", "player_id"]), (1, ["game_id", "team"])):
        a, b = out["full"][i], out["trunc"][i]
        a = a[a.kickoff < cut].set_index(key).sort_index(); b = b.set_index(key).sort_index()
        idx = a.index.intersection(b.index)
        if len(idx) < 0.95 * len(b):
            bad.append({"table": "player" if i == 0 else "team", "column": "(rows)", "rows": int(len(b) - len(idx))})
        for c in b.columns:
            if c not in a.columns or not pd.api.types.is_numeric_dtype(b[c]):
                continue
            x, y = a.loc[idx, c].astype(float).to_numpy(), b.loc[idx, c].astype(float).to_numpy()
            diff = ~(np.isclose(x, y, rtol=1e-6, atol=1e-9) | (np.isnan(x) & np.isnan(y)))
            if diff.any():
                bad.append({"table": "player" if i == 0 else "team", "column": c, "rows": int(diff.sum())})
    res.update(status="PASS" if not bad else "FAIL", changed=bad, rows_checked=int((out["trunc"][0].kickoff < cut).sum()))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "qa_leak.json", "w"), indent=1)
    print(f"leak test {res['status']}: {len(bad)} feature columns change when data after {cut:%Y-%m-%d} is removed")
    for b in bad[:20]:
        print("  ", b)
    return 0 if not bad else 1


# ---------------------------------------------------------------- live-vs-backtest parity
def _replay_week(season, sched, wk, wx_mode=None):
    """The backtest knows game-day facts the live board doesn't: who actually played, the actual weather, the actual
    starting QB. Replay the last fully graded week the way the live board builds it (raw data cut back to the Saturday
    night before, roster + injury report for who's active, no forecast, depth-chart QB) and compare its projections with
    the backtest's for the same players and with the actual results. A gap here is a live input that's worse than the
    backtest assumed."""
    import subprocess, os
    g = sched[sched.week == wk].copy()
    g["kick_utc"] = (pd.to_datetime(g.gameday + " " + g.gametime).dt.tz_localize("US/Eastern").dt.tz_convert("UTC").dt.tz_localize(None))
    sun = g[pd.to_datetime(g.gameday).dt.dayofweek == 6]
    T = (sun.kick_utc.min() if len(sun) else g.kick_utc.max()) - pd.Timedelta(hours=12)
    replay = set(g[g.kick_utc >= T].game_id)
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="parity_"))
    try:
        root = tmp / "props"; (root / "pipeline").mkdir(parents=True)
        for f in pathlib.Path(__file__).resolve().parent.glob("*.py"):
            shutil.copy(f, root / "pipeline" / f.name)
        raw = root / "data" / "raw"; proc = root / "data" / "processed"; proc.mkdir(parents=True); (root / "out").mkdir()
        cut_files = {f"pbp/play_by_play_{season}.parquet", "schedules/games.parquet", f"stats_player/stats_player_week_{season}.parquet",
                     f"snap_counts/snap_counts_{season}.parquet", f"injuries/injuries_{season}.parquet",
                     f"weekly_rosters/roster_weekly_{season}.parquet", f"depth_charts/depth_charts_{season}.parquet"}
        for f in RAW.rglob("*.parquet"):
            rel = f.relative_to(RAW).as_posix(); (raw / rel).parent.mkdir(parents=True, exist_ok=True)
            if rel not in cut_files:
                os.symlink(f, raw / rel)
        rd = lambda rel: pd.read_parquet(RAW / rel)
        x = rd(f"pbp/play_by_play_{season}.parquet"); x[~x.game_id.isin(replay) & (x.week <= wk)].to_parquet(raw / f"pbp/play_by_play_{season}.parquet")
        x = rd("schedules/games.parquet"); m = x.game_id.isin(replay) | ((x.season == season) & (x.week > wk))
        for c in ("result", "home_score", "away_score", "total", "overtime"):
            x.loc[m, c] = np.nan
        x.to_parquet(raw / "schedules/games.parquet")
        x = rd(f"stats_player/stats_player_week_{season}.parquet"); x[~x.game_id.isin(replay) & (x.week <= wk)].to_parquet(raw / f"stats_player/stats_player_week_{season}.parquet")
        x = rd(f"snap_counts/snap_counts_{season}.parquet"); x[~x.game_id.isin(replay) & (x.week <= wk)].to_parquet(raw / f"snap_counts/snap_counts_{season}.parquet")
        x = rd(f"injuries/injuries_{season}.parquet"); x[x.week <= wk].to_parquet(raw / f"injuries/injuries_{season}.parquet")
        x = rd(f"weekly_rosters/roster_weekly_{season}.parquet"); x[x.week <= wk].to_parquet(raw / f"weekly_rosters/roster_weekly_{season}.parquet")
        x = rd(f"depth_charts/depth_charts_{season}.parquet"); x[pd.to_datetime(x.dt).dt.tz_localize(None) < T].to_parquet(raw / f"depth_charts/depth_charts_{season}.parquet")
        shutil.copy(PROC / f"artifacts_{season}.pkl", proc / f"artifacts_{season}.pkl")
        code = f"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, {str(root / 'pipeline')!r})
import run_week
from common import MARKETS
wx = None
if {wx_mode!r} == "actual":   # diagnosis only: give the replay each game's actual weather
    gm = pd.read_parquet({str(PROC / 'games.parquet')!r})
    wx = {{r.game_id: dict(temp_f=r.temp_f, wind_mph=r.wind_mph, precip=r.precip or 0) for r in gm.itertuples() if r.game_id in {sorted(replay)!r} and r.temp_f == r.temp_f}}
R = run_week.simulate_upcoming(days=3, sims=4000, now={str(T)!r}, wx_override=wx)
pos = R["pdf"].set_index("player_id").position.to_dict()
rows = []
for gid, sims in R["sims_by_game"].items():
    for pid, st in sims.items():
        for m, spec in MARKETS.items():
            v = st.get(spec[1])
            if v is None: continue
            rows.append(dict(game_id=gid, player_id=pid, market=m, live_mean=float(np.mean(v)), live_median=float(np.median(v))))
pd.DataFrame(rows).to_parquet({str(tmp / 'live.parquet')!r})
R["feat"][R["feat"].game_id.isin({sorted(replay)!r})].to_parquet({str(tmp / 'feat.parquet')!r})
R["pdf"][[c for c in ("game_id","team","player_id","position","m_tgt","m_carry","m_rectd","m_rushtd","is_starter_qb") if c in R["pdf"]]].to_parquet({str(tmp / 'pdf.parquet')!r})
"""
        r = subprocess.run([sys.executable, "-c", code], cwd=root / "pipeline", capture_output=True, text=True, timeout=560)
        if r.returncode != 0:
            raise RuntimeError(f"week {wk} replay failed: {r.stderr[-1500:]}")
        live = pd.read_parquet(tmp / "live.parquet")
        shutil.copy(tmp / "pdf.parquet", OUT / "qa_parity_players.parquet")   # the live board's player list and usage, for diagnosis
        live.to_parquet(OUT / "qa_parity_live.parquet")
        shutil.copy(tmp / "feat.parquet", OUT / "qa_parity_feat.parquet")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    bt = pd.read_parquet(OUT / f"proj_backtest_{season}.parquet")
    bt = bt[bt.game_id.isin(replay) & bt.actual.notna()]
    j = bt.merge(live, on=["game_id", "player_id", "market"], how="left").assign(replay_week=wk)
    return T, replay, j


def _summ(j):
    out = {}
    for mk in MARKETS:
        y = j[j.market == mk]
        if y.empty:
            continue
        z = y[y.live_mean.notna()]
        out[mk] = {"n": int(len(y)), "missing_live": int(y.live_mean.isna().sum()),
                   "live_vs_backtest": round(float(z.live_mean.sum() / max(1e-9, z["mean"].sum()) - 1), 4) if len(z) else None,
                   "err_backtest": round(float((z.actual - z["mean"]).abs().mean()), 3) if len(z) else None,
                   "err_live": round(float((z.actual - z.live_mean).abs().mean()), 3) if len(z) else None,
                   "over_live": round(float(np.mean(z.actual > z.live_median)), 3) if len(z) else None,
                   "under_live": round(float(np.mean(z.actual < z.live_median)), 3) if len(z) else None}
    return out


RUSH_CAL_BOUNDS = (0.95, 1.08)


def _carry_cal(j):
    """Factor on live carry shares that brings live rushing volume to the backtest's scale (the rules were tested on the
    backtest's projections). Pooled rush-attempt gap over the replayed weeks; 1.0 unless 150+ player-games."""
    z = j[(j.market == "rush_att") & j.live_mean.notna()]
    if len(z) < 150:
        return 1.0, None, int(len(z))
    gap = z.live_mean.sum() / z["mean"].sum() - 1
    return float(np.clip(1 / (1 + gap), *RUSH_CAL_BOUNDS)), float(gap), int(len(z))


def parity(wx_mode=None, weeks=4):
    """Replay the last `weeks` fully graded weeks the way the live board builds them (see _replay_week); pool the gaps;
    work out the live rushing correction and test it leave-one-week-out against actual results."""
    season = int(pd.read_parquet(PROC / "games.parquet", columns=["season"]).season.max())
    sched = pd.read_parquet(RAW / "schedules" / "games.parquet")
    sched = sched[(sched.season == season) & (sched.game_type == "REG")]
    snaps = pd.read_parquet(RAW / "snap_counts" / f"snap_counts_{season}.parquet", columns=["game_id", "week"])
    done = sched[sched.result.notna()]
    full = [int(w) for w in sorted(done.week.unique()) if set(done[done.week == w].game_id) <= set(snaps.game_id)]
    if not full:
        res = {"status": "SKIP", "why": "no fully graded week yet"}
        json.dump(res, open(OUT / "qa_parity.json", "w"), indent=1); return res
    parts, per_week = [], {}
    for wk in full[-weeks:]:
        try:
            T, replay, j = _replay_week(season, sched, wk, wx_mode)
        except Exception as e:
            per_week[wk] = {"status": "ERROR", "why": str(e)[-600:]}; continue
        parts.append(j); per_week[wk] = {"status": "OK", "games": len(replay), "built_as_of": str(T), "markets": _summ(j)}
        print(f"  replayed week {wk}: {len(replay)} games", flush=True)
    if not parts:
        res = {"status": "ERROR", "why": "; ".join(v.get("why", "") for v in per_week.values())[:1500], "weeks": per_week}
        json.dump(res, open(OUT / "qa_parity.json", "w"), indent=1, default=str); return res
    J = pd.concat(parts); J.to_parquet(OUT / "qa_parity_rows.parquet")
    c, gap, n = _carry_cal(J)
    # leave one week out: fit the factor on the other weeks, apply it to this week, compare with actual results
    loo = []
    for wk in sorted(J.replay_week.unique()):
        ci, _, ni = _carry_cal(J[J.replay_week != wk])
        z = J[(J.replay_week == wk) & J.market.isin(["rush_att", "rush_yds"]) & J.live_mean.notna()]
        for mk, y in z.groupby("market"):
            loo.append(dict(week=int(wk), market=mk, factor=ci, n=len(y),
                            err_raw=float((y.actual - y.live_mean).abs().mean()), err_cal=float((y.actual - ci * y.live_mean).abs().mean()),
                            err_bt=float((y.actual - y["mean"]).abs().mean()),
                            bias_raw=float(y.actual.sum() / y.live_mean.sum() - 1), bias_cal=float(y.actual.sum() / (ci * y.live_mean).sum() - 1),
                            bias_bt=float(y.actual.sum() / y["mean"].sum() - 1),
                            over_raw=float(np.mean(y.actual > y.live_median)), under_raw=float(np.mean(y.actual < y.live_median)),
                            over_cal=float(np.mean(y.actual > ci * y.live_median)), under_cal=float(np.mean(y.actual < ci * y.live_median))))
    L = pd.DataFrame(loo)
    held = {}
    for mk, y in L.groupby("market"):
        w = y.n / y.n.sum()
        held[mk] = {k: round(float((y[k] * w).sum()), 4) for k in ("err_raw", "err_cal", "err_bt", "bias_raw", "bias_cal", "bias_bt",
                                                                     "over_raw", "under_raw", "over_cal", "under_cal")}
    ok_weeks = sorted(int(k) for k, v in per_week.items() if v["status"] == "OK")
    last = ok_weeks[-1]
    res = {"status": "OK", "week": last, "weeks": ok_weeks, "games": per_week[last]["games"], "built_as_of": per_week[last]["built_as_of"],
           "markets": _summ(J), "per_week": {str(k): v for k, v in per_week.items()},
           "rush_cal": {"carry": round(c, 4), "gap": None if gap is None else round(gap, 4), "n": n, "held_out": held,
                        "by_week": L.round(4).to_dict("records")}}
    json.dump(res, open(OUT / "qa_parity.json", "w"), indent=1, default=str)
    return res


# ---------------------------------------------------------------- simulator checks
def sim_checks(season, n_games=12, n_sims=2000):
    """Run the simulator on this season's last completed games and check (1) teammates' targets and carries never exceed
    the team pool in any simulated game, and (2) the injury path: with a team's lead back removed and his usage shared out
    the way the 'player out' scenarios do it, total team carries stay the same and his backup gets more."""
    import pickle, zlib
    from simulate import simulate_game, build_tables
    f = PROC / f"artifacts_{season}.pkl"
    if not f.exists():
        return ["simulator checks: no saved models for this season"], {}
    art = pickle.load(open(f, "rb")); pdf, tdf, kick, disp = art["pdf"], art["tdf"], art["kick"], art["disp"]
    tabs = build_tables(art["raw_tables"])
    gids = [g for g, t in tdf[tdf.points.notna()].groupby("game_id") if len(t) == 2 and t.mu_pass_att.notna().all() and t.itt.notna().all()][-n_games:]
    fails, viol, inj = [], 0, []
    for gid in gids:
        tr, pl, kk = tdf[tdf.game_id == gid], pdf[pdf.game_id == gid], kick[kick.game_id == gid]
        sim = simulate_game(tr, pl, kk, disp, tabs, n_sims=n_sims, seed=zlib.crc32(gid.encode()))
        for t, T in sim["__team__"].items():
            if "carry_pool" not in T:
                return ["simulator checks: the simulator doesn't report team pools (joint allocation missing)"], {}
            ids = [p for p in pl[pl.team == t].player_id if p in sim]
            viol += int(np.sum(sum(sim[p].get("targets", 0) for p in ids) > T["target_pool"]))
            viol += int(np.sum(sum(sim[p].get("carries", 0) for p in ids) > T["carry_pool"]))
            rb = pl[(pl.team == t) & (pl.position == "RB")].sort_values("m_carry", ascending=False)
            if len(rb) >= 2 and rb.m_carry.iloc[0] >= 0.3:
                lead, back = rb.player_id.iloc[0], rb.player_id.iloc[1]
                x = pl[pl.player_id != lead].copy(); mate = (x.team == t) & x.position.isin(["RB", "FB", "WR", "TE"])
                v = float(rb.m_carry.iloc[0]); w = x.loc[mate, "m_carry"].fillna(0).clip(lower=0)
                x.loc[mate, "m_carry"] = (w + v * w / w.sum()).clip(upper=0.95)
                s2 = simulate_game(tr, x, kk, disp, tabs, n_sims=n_sims, seed=zlib.crc32(gid.encode()))
                before = float(np.mean(sum(sim[p].get("carries", 0) for p in ids)))
                after = float(np.mean(sum(s2[p].get("carries", 0) for p in ids if p != lead and p in s2)))
                inj.append(dict(game=gid, team=t, total_before=before, total_after=after,
                                backup_before=float(np.mean(sim[back].get("carries", 0))), backup_after=float(np.mean(s2[back].get("carries", 0)))))
    if viol:
        fails.append(f"simulator: teammates exceeded the team's targets or carries in {viol} simulated games")
    I = pd.DataFrame(inj)
    if len(I):
        drift = float((I.total_after / I.total_before - 1).abs().max())
        if drift > 0.03:
            fails.append(f"injury path: team carries changed {drift:.1%} when a lead back was removed (should stay the same)")
        if not (I.backup_after > I.backup_before).all():
            fails.append("injury path: a backup back didn't gain carries when the lead back was removed")
    return fails, {"games": len(gids), "sims": n_sims, "pool_violations": viol, "injury_cases": int(len(I)),
                   "injury_max_team_carry_change": round(float((I.total_after / I.total_before - 1).abs().max()), 4) if len(I) else None}


# ---------------------------------------------------------------- board integrity
def board_checks(d, enc, lock):
    fails, notes = [], []
    games = d.get("games", [])
    players = [p for g in games for p in g["players"]]
    if not games or len(players) < 100:
        fails.append(f"board has {len(games)} games and {len(players)} players (need 1+ and 100+)")
    now = pd.Timestamp.now(tz="UTC")
    for g in games:
        gid = g["id"]
        ids = [p["id"] for p in g["players"]]
        if len(ids) != len(set(ids)):
            fails.append(f"{gid}: a player is listed twice")
        for t in (g["home"], g["away"]):
            tp = [p for p in g["players"] if p["team"] == t]
            nqb, nk = sum(p["pos"] == "QB" for p in tp), sum(p["pos"] == "K" for p in tp)
            if tp and nqb != 1:
                fails.append(f"{gid} {t}: {nqb} QBs (need exactly 1)")
            if nk > 1:
                fails.append(f"{gid} {t}: {nk} kickers")
        for p in g["players"]:
            if p.get("st") in ("Out", "Doubtful"):
                fails.append(f"{gid}: {p['name']} is {p['st']} but on the board")
            for m, v in p["mk"].items():
                s = v.get("s") or []
                if not s or any(x < 0 or x > 10000 for x in s) or any(b > a for a, b in zip(s, s[1:])) or v["m"] < 0:
                    fails.append(f"{gid}: {p['name']} {m} has a broken distribution"); break
        for oid, sc in (g.get("scn") or {}).items():
            if sc["pos"] == "QB" or any(q["team"] != sc["team"] for q in sc["p"]):
                fails.append(f"{gid}: bad 'player out' scenario for {sc['name']}")
        w = g.get("wx") or {}
        if w.get("indoor") != 1 and (w.get("temp_f") is None or w.get("wind_mph") is None):
            fails.append(f"{gid}: outdoor game with no weather (the models shift arbitrarily on blank weather)")
        if pd.Timestamp(g["kickoff"]) < now - pd.Timedelta(hours=4):
            notes.append(f"{gid} kicked off more than 4 hours before this check")
    # injury tags must match the official report for each game's week (Questionable players on the board)
    try:
        inj = pd.read_parquet(RAW / "injuries" / f"injuries_{d['season']}.parquet")
        for g in games:
            wk = int(g["id"].split("_")[1])
            q = set(inj[(inj.week == wk) & (inj.report_status == "Questionable")].gsis_id)
            on = {p["id"] for p in g["players"]}
            tagged = {p["id"] for p in g["players"] if p.get("st") == "Questionable"}
            if (q & on) != tagged:
                fails.append(f"{g['id']}: Questionable tags don't match the official report ({len(q & on)} on the report, {len(tagged)} tagged)")
    except FileNotFoundError:
        notes.append("no injury file to check tags against")
    # encrypted copy: right lock, no readable names, sane size
    if set(enc) != {"lock", "enc"}:
        fails.append("data.enc.json is not an encrypted board file")
    elif lock is not None and enc["lock"] != {k: lock[k] for k in ("iter", "salt", "iv", "priv")}:
        fails.append("data.enc.json is not locked with board/lock.json (the ATS board's PIN)")
    raw = json.dumps(enc)
    names = {p["name"] for g in games for p in g["players"] + [q for sc in (g.get("scn") or {}).values() for q in sc["p"]]}
    if any(n and n in raw for n in names):
        fails.append("player names readable in the encrypted file")
    mb = len(raw) / 1e6
    if mb > 5:
        fails.append(f"encrypted board is {mb:.1f} MB (limit 5 MB)")
    if not d.get("blend") or not d.get("rules"):
        fails.append("tested settings (blend, rules) missing from the board")
    stats = {"games": len(games), "players": len(players), "scenarios": sum(len(g.get("scn") or {}) for g in games),
             "questionable": sum(p.get("st") == "Questionable" for p in players), "enc_mb": round(mb, 2)}
    return fails, notes, stats


# ---------------------------------------------------------------- projections vs results
def grade(x):
    over, under = float(np.mean(x.actual > x["median"])), float(np.mean(x.actual < x["median"]))
    return {"n": int(len(x)), "over": round(over, 3), "under": round(under, 3),
            "in80": round(float(np.mean((x.actual >= x.q10) & (x.actual <= x.q90))), 3),
            "mae": round(float((x.actual - x["mean"]).abs().mean()), 2),
            "mae_naive": round(float((x.actual - x.naive).abs().mean()), 2) if x.naive.notna().any() else None,
            "bias": round(float((x.actual - x["mean"]).mean()), 2)}


def projection_checks(season):
    f = OUT / f"proj_backtest_{season}.parquet"
    if not f.exists():
        return [f"no projection backtest for {season} (run backtest_proj.py first)"], [], {}
    p = pd.read_parquet(f)
    p = p[p.actual.notna()]
    if p.empty:
        return [], ["no completed games this season yet"], {}
    last = int(p.week.max())
    fails, warns, out = [], [], {"last_week": last, "last_week_games": int(p[p.week == last].game_id.nunique()), "markets": {}}
    worse = []
    for m in MARKETS:
        x = p[p.market == m]
        if x.empty:
            continue
        r = {"last_week": grade(x[x.week == last]), "last4": grade(x[x.week > last - 4]), "season": grade(x)}
        out["markets"][m] = r
        s, l4 = r["season"], r["last4"]
        if s["mae_naive"] and s["mae"] > s["mae_naive"]:
            worse.append(m)
        if m in BET_MARKETS or m == "pass_yds":
            if l4["n"] >= 150 and abs(l4["over"] - l4["under"]) > 0.12:
                warns.append(f"{m}: last 4 weeks {l4['over']:.0%} over / {l4['under']:.0%} under the projected median (drift)")
            if l4["n"] >= 150 and not 0.72 <= l4["in80"] <= 0.88:
                warns.append(f"{m}: last 4 weeks {l4['in80']:.0%} of results inside the 80% range (should be about 80%)")
            if l4["mae_naive"] and l4["mae"] > l4["mae_naive"]:
                warns.append(f"{m}: last 4 weeks less accurate than a 4-game average ({l4['mae']} vs {l4['mae_naive']})")
    if len(worse) >= 3:
        fails.append(f"season to date the model is less accurate than a 4-game average in {len(worse)} markets ({', '.join(worse)})")
    return fails, warns, out


# ---------------------------------------------------------------- check command
def check():
    from build_board import encrypt
    d = json.load(open(BOARD / "data.json"))
    enc = json.load(open(BOARD / "data.enc.json"))
    lock = json.load(open(BOARD / "lock.json")) if (BOARD / "lock.json").exists() else None
    fails, notes, stats = board_checks(d, enc, lock)
    lk = json.load(open(OUT / "qa_leak.json")) if (OUT / "qa_leak.json").exists() else None
    if lk is None:
        fails.append("leak test not run (python pipeline/qa_gate.py leak)")
    elif lk["status"] != "PASS":
        fails.append("leak test failed: " + ", ".join(f"{b['table']}.{b['column']}" for b in lk["changed"][:8]))
    elif pd.Timestamp(lk["ran"]) < pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=12):
        fails.append("leak test result is older than this build (run it again)")
    pf, warns, proj = projection_checks(d["season"])
    fails += pf
    sf, simr = sim_checks(d["season"])
    fails += sf
    par = json.load(open(OUT / "qa_parity.json")) if (OUT / "qa_parity.json").exists() else None
    if par is None or par.get("status") != "OK":
        notes.append("live-vs-backtest replay not run" + (f": {par.get('why', '')[:200]}" if par else ""))
    else:
        c = (d.get("live_cal") or {}).get("carry", 1.0)
        for m in BET_MARKETS + ["pass_yds"]:
            v = par["markets"].get(m, {}).get("live_vs_backtest")
            if v is None:
                continue
            adj = (1 + v) * c - 1 if m in ("rush_yds", "rush_att") else v   # what's left after the live rushing correction
            if abs(adj) > 0.03:
                warns.append(f"{m}: built the live way, weeks {par['weeks'][0]}-{par['weeks'][-1]} projections were {adj:+.1%} vs the backtest's"
                             + (f" after the x{c:.3f} rushing correction" if m in ("rush_yds", "rush_att") and c != 1.0 else "")
                             + " (live inputs differ from what the rules were tested on)")
    status = "FAIL" if fails else "WARN" if warns else "PASS"
    rep = {"status": status, "checked": now_iso(), "fails": fails, "warnings": warns, "notes": notes, "board": stats,
           "leak": {k: lk[k] for k in ("status", "cutoff", "rows_checked")} if lk else None, "projections": proj, "parity": par, "simulator": simr}
    json.dump(rep, open(OUT / "qa_report.json", "w"), indent=1)
    # short report card on the board (the full report stays in out/qa_report.json)
    card = {"status": status, "checked": rep["checked"], "fails": fails, "warnings": warns, "last_week": proj.get("last_week"), "last_week_games": proj.get("last_week_games"),
            "leak": lk["status"] if lk else "not run", "simulator": simr,
            "parity": {"week": par["week"], "weeks": par.get("weeks", [par["week"]]), "carry": (d.get("live_cal") or {}).get("carry", 1.0),
                       "raw": {m: par["markets"][m]["live_vs_backtest"] for m in par["markets"]},
                       "m": {m: ((1 + v) * (d.get("live_cal") or {}).get("carry", 1.0) - 1 if m in ("rush_yds", "rush_att") else v)
                             for m, v in ((m, par["markets"][m]["live_vs_backtest"]) for m in par["markets"]) if v is not None},
                       "held_out": (par.get("rush_cal") or {}).get("held_out", {}).get("rush_yds")} if par and par.get("status") == "OK" else None,
            "rows": [{"m": m, **{k: proj["markets"][m]["last4"][k] for k in ("n", "over", "under", "in80")},
                      "lw_over": proj["markets"][m]["last_week"]["over"], "lw_under": proj["markets"][m]["last_week"]["under"], "lw_n": proj["markets"][m]["last_week"]["n"],
                      "mae": proj["markets"][m]["season"]["mae"], "mae_naive": proj["markets"][m]["season"]["mae_naive"]}
                     for m in BET_MARKETS + ["pass_yds"] if m in proj.get("markets", {})]}
    d["qa"] = card
    json.dump(d, open(BOARD / "data.json", "w"), separators=(",", ":"), allow_nan=False)
    if lock is not None:
        json.dump(encrypt(d, lock), open(BOARD / "data.enc.json", "w"), separators=(",", ":"))
    print(f"QA {status}: {stats}")
    for f in fails:
        print("  FAIL", f)
    for w in warns:
        print("  WARN", w)
    for n in notes:
        print("  note", n)
    if proj.get("markets"):
        print(f"  projections vs results (week {proj['last_week']} / last 4 weeks):")
        for r in card["rows"]:
            print(f"    {r['m']:11s} last week {r['lw_over']:.0%} over {r['lw_under']:.0%} under (n {r['lw_n']}); "
                  f"last 4 {r['over']:.0%} over {r['under']:.0%} under, {r['in80']:.0%} in 80% range; season error {r['mae']} vs {r['mae_naive']} baseline")
    return 1 if fails else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "parity":
        args = sys.argv[2:]
        nw = int(args[args.index("--weeks") + 1]) if "--weeks" in args else 4
        r = parity("actual" if "actual" in args else None, nw)
        print(f"parity weeks {r.get('weeks')}: {r['status']} {r.get('why', '')}")
        for m, v in r.get("markets", {}).items():
            print(f"  {m:11s} n {v['n']:4d}  live vs backtest {v['live_vs_backtest']:+.1%}  error backtest {v['err_backtest']} live {v['err_live']}  live over/under {v['over_live']:.0%}/{v['under_live']:.0%}")
        if r.get("rush_cal"):
            rc = r["rush_cal"]; print(f"  live carry correction x{rc['carry']} (pooled rush-attempt gap {rc['gap']}, n {rc['n']})")
            for mk, h in rc["held_out"].items():
                print(f"  held-out {mk}: error raw {h['err_raw']:.3f} corrected {h['err_cal']:.3f} backtest {h['err_bt']:.3f} | actual vs projection raw {h['bias_raw']:+.1%} corrected {h['bias_cal']:+.1%} backtest {h['bias_bt']:+.1%} | over/under raw {h['over_raw']:.0%}/{h['under_raw']:.0%} corrected {h['over_cal']:.0%}/{h['under_cal']:.0%}")
            for wk, v in r["per_week"].items():
                if v["status"] == "OK":
                    mm = v["markets"]; print(f"  week {wk}: rush yds {mm['rush_yds']['live_vs_backtest']:+.1%}  rush att {mm['rush_att']['live_vs_backtest']:+.1%}  rec yds {mm['rec_yds']['live_vs_backtest']:+.1%}  pass yds {mm['pass_yds']['live_vs_backtest']:+.1%}")
        sys.exit(0)
    sys.exit(leak() if cmd == "leak" else check())
