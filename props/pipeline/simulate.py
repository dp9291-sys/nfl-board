"""Monte Carlo game simulator.

One simulation = one full game script:
  drives -> TD / FG outcomes per drive (calibrated to the market implied team totals)
  -> final margin & total -> team pass/rush volume conditioned on that script
  -> player usage (Beta-Binomial shares) -> efficiency (Beta catch/completion rates, empirical per-play
     yardage convolutions with a game-level efficiency shock) -> touchdowns allocated by red-zone/TD-share models.
Every player's stat line comes out of the same simulated game, so correlations (QB yards vs WR yards,
blowouts vs RB carries, etc.) are preserved.
"""
import numpy as np
import pandas as pd

YMIN, YMAX = -20, 99


class SumTables:
    """CDFs of the sum of k i.i.d. per-play yardages (empirical pmf), for fast inverse sampling."""

    def __init__(self, samples: np.ndarray, kmax: int):
        x = np.clip(np.round(samples).astype(int), YMIN, YMAX)
        pmf = np.bincount(x - YMIN, minlength=YMAX - YMIN + 1).astype(float)
        pmf /= pmf.sum()
        self.mu = float((np.arange(YMIN, YMAX + 1) * pmf).sum())
        self.var = float(((np.arange(YMIN, YMAX + 1) - self.mu) ** 2 * pmf).sum())
        self.kmax = kmax
        self.grids, self.cdfs = [np.array([0.0])], [np.array([1.0])]
        cur = np.array([1.0]); lo = 0
        for k in range(1, kmax + 1):
            cur = np.convolve(cur, pmf); lo += YMIN
            keep = cur > 1e-9
            first, last = np.argmax(keep), len(keep) - np.argmax(keep[::-1])
            g = np.arange(lo, lo + len(cur))[first:last]
            c = np.cumsum(cur[first:last]); c /= c[-1]
            self.grids.append(g.astype(float)); self.cdfs.append(c)

    def sample(self, k: np.ndarray, u: np.ndarray) -> np.ndarray:
        out = np.zeros(len(k))
        k = np.minimum(k, self.kmax)
        for kv in np.unique(k):
            if kv == 0:
                continue
            m = k == kv
            idx = np.searchsorted(self.cdfs[kv], u[m])
            out[m] = self.grids[kv][np.minimum(idx, len(self.grids[kv]) - 1)]
        return out


def build_tables(raw_tables: dict):
    kmax = {"rec": 25, "rush": 45, "pass": 50}
    return {k: SumTables(v, kmax[k.split("_")[0]]) for k, v in raw_tables.items()}


def _beta(rng, m, kappa, n):
    m = np.clip(m, 1e-4, 1 - 1e-4)
    return rng.beta(m * kappa, (1 - m) * kappa, size=n)


def _alloc(rng, base, shares, kappa, n, solo=None):
    """Split a team's simulated volume (targets or carries) among its players in one draw: shares come from one
    Dirichlet (mean = each player's predicted share, concentration kappa), then the pool is split multinomially, so
    teammates compete for the same volume and never exceed the pool. An 'other' bucket takes the share no listed player is
    expected to get. The pool is the team's volume x max(1, sum of shares): the share models are fit player by player and
    sum a little over 1 (about 1.03 for carries), and pooling that keeps every player's average exactly as predicted.
    (Drawing shares separately and rescaling them pulls the lead player down about 5%: he is most of the total.)
    solo: {index: kappa} for players drawn first with their own Beta spread (quarterbacks' carries); everyone else splits
    what's left, with means kept so each player's average is still pool x share / max(1, sum).
    Returns (allocation n x k, pool)."""
    pool = np.asarray(base, dtype=np.int64)
    if not shares:
        return np.zeros((n, 0), dtype=np.int64), pool
    m = np.clip(np.asarray(shares, dtype=float), 1e-4, None)
    T = max(1.0, float(m.sum()))
    pool = np.round(pool * T).astype(np.int64)
    out = np.zeros((n, len(m)), dtype=np.int64)
    left = pool.copy()
    solo = solo or {}
    for j, kj in solo.items():
        out[:, j] = rng.binomial(left, np.clip(_beta(rng, m[j] / T, kj, n) * pool / np.maximum(left, 1), 0, 1))
        left = left - out[:, j]
    rest = [j for j in range(len(m)) if j not in solo]
    if rest:
        mr = m[rest]; Tr = T - float(sum(m[j] for j in solo))
        a = np.append(mr, Tr - mr.sum()) if Tr - mr.sum() > 1e-6 else mr
        P = rng.dirichlet(kappa * a / a.sum(), size=n)
        out[:, rest] = rng.multinomial(left, P)[:, :len(mr)]
    return out, pool


def _lognorm(rng, v, n):
    if v <= 0:
        return np.ones(n)
    s2 = np.log1p(v)
    return np.exp(rng.normal(-s2 / 2, np.sqrt(s2), n))


WIND_BASE = 10.0


def wind_factor(team_rows: pd.DataFrame, k) -> float:
    """Scale for passing and receiving yards in strong wind. The component models under-react to wind (in 15+ mph games
    passing yards came in about 5% under projection). k is fit walk-forward on earlier seasons' backtests
    (backtest_proj.fit_wind_k) and stored with each season's settings as disp["wind_k"]."""
    if not k:
        return 1.0
    w = float(team_rows.wind_mph.iloc[0]) if "wind_mph" in team_rows else np.nan
    ind = float(team_rows.indoor.iloc[0]) if "indoor" in team_rows else 0.0
    if not np.isfinite(w) or ind == 1 or w <= WIND_BASE:
        return 1.0
    return float(max(0.8, 1 - k * (w - WIND_BASE)))


def simulate_game(team_rows: pd.DataFrame, players: pd.DataFrame, kickers: pd.DataFrame, disp: dict, tables: dict,
                  n_sims: int = 4000, seed: int = 0) -> dict:
    """team_rows: the 2 team rows for the game. players: eligible player rows with m_* params.
    Returns {player_id: {stat: np.ndarray}} plus '__team__' summaries."""
    rng = np.random.default_rng(seed)
    N = n_sims
    teams = team_rows.set_index("team")
    names = list(teams.index)
    # ---- drives
    bd = disp["drives_beta"]
    mu_d = []
    for t in names:
        r = teams.loc[t]
        x = [1, r.tm_drives if pd.notna(r.tm_drives) else 11, r.opp_tm_drives if pd.notna(r.opp_tm_drives) else 11,
             r.tm_sec_per_play if pd.notna(r.tm_sec_per_play) else 31, r.opp_tm_sec_per_play if pd.notna(r.opp_tm_sec_per_play) else 31, r.total_line]
        mu_d.append(float(np.dot(bd, x)))
    mu_game = np.mean(mu_d)
    base = rng.normal(mu_game, max(0.6, disp["drives_sd"] * 0.75), N)
    D = {names[0]: np.clip(np.round(base), 6, 17).astype(int)}
    D[names[1]] = np.clip(D[names[0]] + rng.choice([-1, 0, 0, 1], size=N), 6, 17)
    # ---- scoring
    xp = disp["xp_rate"]
    TD, FG, XP, PTS = {}, {}, {}, {}
    for t in names:
        r = teams.loc[t]
        itt = r.itt
        td_r = max(0.05, disp["td_rate_beta"][0] + disp["td_rate_beta"][1] * itt)
        fg_r = max(0.04, disp["fg_rate_beta"][0] + disp["fg_rate_beta"][1] * itt)
        f = itt / (mu_game * ((6 + xp) * td_r + 3 * fg_r))
        p_td, p_fg = np.clip(td_r * f, 0.03, 0.7), np.clip(fg_r * f, 0.03, 0.5)
        kk = kickers[kickers.team == t]
        if len(kk) and pd.notna(kk.iloc[0].get("e_fg_pct", np.nan)):
            p_fg = p_fg * np.clip(kk.iloc[0].e_fg_pct / 0.85, 0.92, 1.06)
        TD[t] = rng.binomial(D[t], p_td)
        FG[t] = rng.binomial(D[t] - TD[t], np.clip(p_fg / (1 - p_td), 0, 0.95))
        XP[t] = rng.binomial(TD[t], xp)
        PTS[t] = 6 * TD[t] + XP[t] + 3 * FG[t]
    out = {"__team__": {}}
    for i, t in enumerate(names):
        o = names[1 - i]
        r = teams.loc[t]
        margin = PTS[t] - PTS[o]; total = PTS[t] + PTS[o]
        PA = r.mu_pass_att + disp["pass_att_beta_margin"] * (margin - r.spread) + disp["pass_att_beta_total"] * (total - r.total_line) \
            + rng.normal(0, disp["pass_att_resid_sd"], N)
        RA = r.mu_rush_att + disp["rush_att_beta_margin"] * (margin - r.spread) + disp["rush_att_beta_total"] * (total - r.total_line) \
            + rng.normal(0, disp["rush_att_resid_sd"], N)
        PA = np.clip(np.round(PA), 8, 75).astype(int); RA = np.clip(np.round(RA), 5, 55).astype(int)
        TGT = rng.binomial(PA, disp["targets_per_att"])
        tm_p, tm_r = r.tm_pass_tds, r.tm_rush_tds
        pi_team = tm_p / (tm_p + tm_r) if pd.notna(tm_p) and (tm_p + tm_r) > 0 else disp["pass_td_frac"]
        pi = 0.5 * pi_team + 0.5 * disp["pass_td_frac"]
        pTD = rng.binomial(TD[t], pi); rTD = TD[t] - pTD
        out["__team__"][t] = dict(points=PTS[t], margin=margin, pass_att=PA, rush_att=RA, targets=TGT, tds=TD[t], fgs=FG[t])
        tp = players[players.team == t]
        # joint allocation of the team's targets and carries (see _alloc)
        prow = list(tp.itertuples(index=False))
        ppos = ["RB" if p.position in ("RB", "FB") else p.position for p in prow]
        t_idx = [j for j, p in enumerate(prow) if ppos[j] in ("WR", "TE", "RB") and p.m_tgt > 0]
        c_idx = [j for j, p in enumerate(prow) if p.m_carry > 0.003]
        # each role keeps its own fitted spread: the main group (WR/TE for targets, RBs for carries) splits what's left
        # jointly; the others (RB targets, QB and WR/TE carries) are drawn first from the same pool with their own spread
        TGJ, TPOOL = _alloc(rng, TGT, [prow[j].m_tgt for j in t_idx], disp["kappa_tgt_wrte"], N,
                            solo={k: disp["kappa_tgt_rb"] for k, j in enumerate(t_idx) if ppos[j] == "RB"})
        CRJ, CPOOL = _alloc(rng, RA, [prow[j].m_carry for j in c_idx], disp.get("kappa_carry_rb", 20.0), N,
                            solo={k: disp.get(f"kappa_carry_{'qb' if ppos[j] == 'QB' else 'wr'}", 20.0)
                                  for k, j in enumerate(c_idx) if ppos[j] != "RB"})
        out["__team__"][t].update(target_pool=TPOOL, carry_pool=CPOOL)
        t_col = {j: k for k, j in enumerate(t_idx)}; c_col = {j: k for k, j in enumerate(c_idx)}
        # touchdown allocation weights
        e_ptd = float(np.mean(pTD)); e_rtd = float(np.mean(rTD))
        w_rec = tp.m_rectd.clip(lower=0).fillna(0).to_numpy(); w_rush = tp.m_rushtd.clip(lower=0).fillna(0).to_numpy()
        pr_rec = np.append(w_rec, max(0.0, e_ptd - w_rec.sum()) + 1e-6); pr_rec /= pr_rec.sum()
        pr_rush = np.append(w_rush, max(0.0, e_rtd - w_rush.sum()) + 1e-6); pr_rush /= pr_rush.sum()
        rec_alloc = rng.multinomial(pTD, pr_rec)[:, :-1]
        rush_alloc = rng.multinomial(rTD, pr_rush)[:, :-1]
        for j, p in enumerate(tp.itertuples(index=False)):
            pos = "RB" if p.position in ("RB", "FB") else p.position
            st = {}
            # receiving
            if pos in ("WR", "TE", "RB") and p.m_tgt > 0:
                tg = TGJ[:, t_col[j]]
                rec = rng.binomial(tg, _beta(rng, p.m_catch, disp["kappa_catch"], N))
                tab = tables[f"rec_{pos}"]
                s = p.m_ypr / tab.mu
                yds = np.round(s * _lognorm(rng, disp[f"g_rec_{pos}"], N) * tab.sample(rec, rng.random(N)))
                st.update(targets=tg, receptions=rec, receiving_yards=yds)
            # rushing
            if p.m_carry > 0.003:
                car = CRJ[:, c_col[j]]
                tkey = "RB" if pos == "RB" else ("QB" if pos == "QB" else "WR")
                tab = tables[f"rush_{tkey}"]
                s = p.m_ypc / tab.mu
                yds = np.round(s * _lognorm(rng, disp[f"g_rush_{tkey}"], N) * tab.sample(car, rng.random(N)))
                st.update(carries=car, rushing_yards=yds)
            # passing (starting QB)
            if pos == "QB" and p.is_starter_qb == 1:
                q = rng.beta(disp["qb_share_a"], disp["qb_share_b"], N)
                att = rng.binomial(PA, q)
                cmp_ = rng.binomial(att, _beta(rng, p.m_cmp, disp["kappa_cmp"], N))
                tab = tables["pass"]
                s = p.m_ypcomp / tab.mu
                pyds = np.round(s * _lognorm(rng, disp["g_pass"], N) * tab.sample(cmp_, rng.random(N)))
                ints = rng.binomial(att, p.m_int)
                ptd = rng.binomial(pTD, np.where(PA > 0, att / np.maximum(PA, 1), 0))
                st.update(attempts=att, completions=cmp_, passing_yards=pyds, passing_interceptions=ints, passing_tds=ptd)
            st["anytime_td"] = rec_alloc[:, j] + rush_alloc[:, j]
            st["rushing_tds"] = rush_alloc[:, j]
            st["receiving_tds"] = rec_alloc[:, j]
            out[p.player_id] = st
        for k in kickers[kickers.team == t].itertuples(index=False):
            out[k.player_id] = {"kicking_points": 3 * FG[t] + XP[t]}
    f = wind_factor(team_rows, disp.get("wind_k", 0.0))
    if f < 1.0:
        for st in out.values():
            for c in ("passing_yards", "receiving_yards"):
                if c in st:
                    st[c] = np.round(st[c] * f)
    return out


def prob_over(arr: np.ndarray, line: float) -> float:
    return float(np.mean(arr > line))


def prob_push(arr: np.ndarray, line: float) -> float:
    return float(np.mean(arr == line))


def pit(arr: np.ndarray, y: float, rng=None) -> float:
    lo = np.mean(arr < y); hi = np.mean(arr <= y)
    u = (rng or np.random).random()
    return float(lo + u * (hi - lo))
