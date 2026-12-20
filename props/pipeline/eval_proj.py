"""Summaries of the projection backtest: accuracy vs naive, distribution calibration (PIT), probability calibration."""
import sys
import glob
import numpy as np
import pandas as pd
from common import OUT


def load(seasons=None):
    fs = sorted(glob.glob(str(OUT / "proj_backtest_*.parquet")))
    d = pd.concat([pd.read_parquet(f) for f in fs])
    return d if seasons is None else d[d.season.isin(seasons)]


def summary(d):
    rows = []
    for mk, g in d.groupby("market"):
        g = g.dropna(subset=["actual"])
        n = g.dropna(subset=["naive"])
        y = g.actual
        hist = np.histogram(g.pit.clip(0, 0.9999), bins=10, range=(0, 1))[0] / len(g)
        s = g.dropna(subset=["p_over_syn"])
        o = (s.actual > s.syn_line).astype(float)
        brier = np.mean((s.p_over_syn - o) ** 2)
        base = np.mean((o.mean() - o) ** 2)
        rows.append(dict(market=mk, n=len(g), mae_model=np.mean(np.abs(g["median"] - y)), mae_naive=np.mean(np.abs(n.naive - n.actual)),
                         rmse_model=np.sqrt(np.mean((g["mean"] - y) ** 2)), rmse_naive=np.sqrt(np.mean((n.naive - n.actual) ** 2)),
                         bias=np.mean(g["mean"] - y), cover80=np.mean((y >= g.q10) & (y <= g.q90)),
                         pit_maxdev=np.max(np.abs(hist - 0.1)), pit_lo=hist[0], pit_hi=hist[-1],
                         brier=brier, brier_skill=1 - brier / base, p_over_avg=s.p_over_syn.mean(), over_rate=o.mean()))
    return pd.DataFrame(rows).set_index("market")


def reliability(d, market=None, bins=10):
    s = d.dropna(subset=["p_over_syn"])
    if market:
        s = s[s.market == market]
    o = (s.actual > s.syn_line).astype(float)
    b = pd.cut(s.p_over_syn, np.linspace(0, 1, bins + 1), include_lowest=True)
    return pd.DataFrame({"pred": s.p_over_syn.groupby(b).mean(), "obs": o.groupby(b).mean(), "n": o.groupby(b).size()})


if __name__ == "__main__":
    seasons = [int(x) for x in sys.argv[1:]] or None
    d = load(seasons)
    pd.set_option("display.width", 220)
    print(summary(d).round(3).to_string())
    print(reliability(d).round(3).to_string())
