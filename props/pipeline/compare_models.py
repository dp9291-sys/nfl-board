"""Strict gate for a model or simulator change: compare a candidate against the previous model.

Usage:
  python pipeline/compare_models.py OLD_DIR NEW_DIR [--bets OLD.parquet NEW.parquet] [--out report.json]

OLD_DIR / NEW_DIR hold proj_backtest_<season>.parquet from from-scratch runs of backtest_proj.py (2021 onward).
--bets takes the edge backtest's edge_bets_honest.parquet for each model (needs the odds history file).

Tolerances are fixed here, in advance, and are not to be loosened to let a change through:
  projections, per market and per market x position (groups of 300+ rows):
    average error no more than 1% worse
    share inside the 80% range no more than 2 points further from 80%
    over/under the median balance no more than 3 points worse
    actual/projection no more than 1 point further from 0
  priced lines (with --bets), per market x position (groups of 100+ lines):
    the raw model's average P(over) no more than 3 points further from the actual over rate
    the board's log loss no more than 0.002 worse
  tier A and B results are reported for comparison; they are not a pass/fail test (a lower historical edge is
  information, not a reason to fail or loosen the gate).
Exit code 1 on any failure.
"""
import argparse, glob, json, sys
import numpy as np
import pandas as pd

TOL = dict(err=0.01, in80=0.02, ou=0.03, bias=0.01, p_over=0.03, logloss=0.002)
MIN_PROJ, MIN_LINES = 300, 100


def _proj(d):
    fs = sorted(glob.glob(f"{d}/proj_backtest_*.parquet"))
    if not fs:
        sys.exit(f"no proj_backtest files in {d}")
    return pd.concat([pd.read_parquet(f) for f in fs])


def _stats(x, v):
    act, mu, md, lo, hi = x["actual_o"], x[f"mean_{v}"], x[f"median_{v}"], x[f"q10_{v}"], x[f"q90_{v}"]
    return dict(err=float((act - mu).abs().mean()), in80=float(np.mean((act >= lo) & (act <= hi))),
                ou=float(np.mean(act > md) - np.mean(act < md)), bias=float(act.sum() / mu.sum() - 1))


def projections(old_dir, new_dir):
    a, b = _proj(old_dir), _proj(new_dir)
    j = a.merge(b, on=["game_id", "player_id", "market"], suffixes=("_o", "_n"))
    if len(j) < 0.99 * len(a):
        return [f"projections: only {len(j)} of {len(a)} rows match between the two runs"], {}
    fails, rep = [], {}
    groups = [(m, None, x) for m, x in j.groupby("market")]
    groups += [(m, p, x) for (m, p), x in j.groupby(["market", "position_o"]) if len(x) >= MIN_PROJ]
    for m, pos, x in groups:
        o, n = _stats(x, "o"), _stats(x, "n")
        worse = dict(err=n["err"] / o["err"] - 1 if o["err"] else 0.0, in80=abs(n["in80"] - 0.8) - abs(o["in80"] - 0.8),
                     ou=abs(n["ou"]) - abs(o["ou"]), bias=abs(n["bias"]) - abs(o["bias"]))
        bad = [k for k in worse if worse[k] > TOL[k]]
        key = m if pos is None else f"{m} {pos}"
        rep[key] = dict(n=len(x), old=o, new=n, worse_by=worse, fail=bad)
        if bad:
            fails.append(f"projections {key}: worse than allowed on {', '.join(bad)} "
                         + " ".join(f"{k} {worse[k]:+.3f}" for k in bad))
    return fails, rep


def _ll(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def lines(old_bets, new_bets, positions):
    a, b = pd.read_parquet(old_bets), pd.read_parquet(new_bets)
    k = ["game_id", "which", "snapshot", "book", "market_key", "player", "line"]
    j = a.merge(b, on=k, suffixes=("_o", "_n"))
    j = j[j.result_o.isin(["over", "under"])].copy()
    j["pos"] = j.player_id_o.map(positions).fillna("?")
    fails, rep = [], {}
    y = (j.result_o == "over").astype(float)
    rep["all"] = dict(n=len(j), board_ll_old=_ll(y, j.p_over_o), board_ll_new=_ll(y, j.p_over_n))
    if rep["all"]["board_ll_new"] - rep["all"]["board_ll_old"] > TOL["logloss"]:
        fails.append("priced lines: board log loss worse than allowed overall")
    for (m, pos), x in j.groupby(["market_key", "pos"]):
        if len(x) < MIN_LINES:
            continue
        yy = (x.result_o == "over").astype(float)
        po = x.p_over_model_o / (1 - x.p_push_o.fillna(0)); pn = x.p_over_model_n / (1 - x.p_push_n.fillna(0))
        r = dict(n=len(x), actual_over=float(yy.mean()), model_over_old=float(po.mean()), model_over_new=float(pn.mean()),
                 board_ll_old=_ll(yy, x.p_over_o), board_ll_new=_ll(yy, x.p_over_n), market_ll=_ll(yy, x.fair_over_mkt_o))
        gap_worse = abs(r["model_over_new"] - r["actual_over"]) - abs(r["model_over_old"] - r["actual_over"])
        bad = []
        if gap_worse > TOL["p_over"]:
            bad.append(f"raw model P(over) {r['model_over_new']:.3f} vs actual {r['actual_over']:.3f} (was {r['model_over_old']:.3f})")
        if r["board_ll_new"] - r["board_ll_old"] > TOL["logloss"]:
            bad.append(f"board log loss {r['board_ll_old']:.4f} -> {r['board_ll_new']:.4f}")
        r["fail"] = bad; rep[f"{m} {pos}"] = r
        fails += [f"priced lines {m} {pos}: {s}" for s in bad]
    tiers = {}
    for v in ("o", "n"):
        x = j[(j.market_key == "rush_yds") & j[f"side_{v}"].eq("under")]
        for t, lo, hi in (("A", 0.04, 0.10), ("B", 0.02, 0.04)):
            s = x[x[f"ev_{v}"].between(lo, hi)]
            tiers[f"{t}_{'old' if v == 'o' else 'new'}"] = dict(rows=len(s), predicted_win=float(s[f"p_under_{v}"].mean()) if len(s) else None,
                                                               actual_win=float(np.mean(s.result_o == "under")) if len(s) else None)
    rep["rush_under_tiers"] = tiers
    return fails, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old_dir"); ap.add_argument("new_dir")
    ap.add_argument("--bets", nargs=2, metavar=("OLD", "NEW"))
    ap.add_argument("--players", default="data/raw/players/players.parquet")
    ap.add_argument("--out", default="out/model_compare.json")
    a = ap.parse_args()
    fails, rep = projections(a.old_dir, a.new_dir)
    out = {"tolerances": TOL, "projections": rep}
    for k, r in rep.items():
        if " " not in k:
            o, n = r["old"], r["new"]
            print(f"{k:11s} error {o['err']:.3f}->{n['err']:.3f} | in80 {o['in80']:.1%}->{n['in80']:.1%} | over-under {o['ou']:+.1%}->{n['ou']:+.1%} | actual/proj {o['bias']:+.1%}->{n['bias']:+.1%}{'  FAIL' if r['fail'] else ''}")
    if a.bets:
        pl = pd.read_parquet(a.players)
        idc = "gsis_id" if "gsis_id" in pl.columns else "player_id"
        f2, r2 = lines(a.bets[0], a.bets[1], pl.set_index(idc)["position"].to_dict())
        fails += f2; out["lines"] = r2
        print(f"priced lines {r2['all']['n']}: board log loss {r2['all']['board_ll_old']:.5f} -> {r2['all']['board_ll_new']:.5f}")
        for k, r in r2.items():
            if k not in ("all", "rush_under_tiers"):
                print(f"  {k:16s} n {r['n']:6d} actual over {r['actual_over']:.1%} model {r['model_over_old']:.1%} -> {r['model_over_new']:.1%} | board log loss {r['board_ll_old']:.4f} -> {r['board_ll_new']:.4f}{'  FAIL' if r['fail'] else ''}")
        for k, r in r2["rush_under_tiers"].items():
            print(f"  rushing under tier {k}: rows {r['rows']} predicted win {r['predicted_win'] or 0:.3f} actual {r['actual_win'] or 0:.3f}")
    out["fails"] = fails
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print("MODEL GATE:", "PASS" if not fails else "FAIL")
    for f in fails:
        print("  FAIL", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
