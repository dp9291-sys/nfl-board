"""Projection = market + learned weights on the few signals with consistent evidence, walk-forward.
Cover odds from empirical CFB margin distributions. Backtest EV tiers on postseason games at flat -110."""
import pandas as pd, numpy as np, json
from scipy import stats as st
import warnings; warnings.filterwarnings('ignore')
M = '/home/claude/model/'
X = pd.read_parquet(M + 'X.parquet')
X = X[X.season <= 2026]
done = X[X.completed & X.spread.notna() & X.margin.notna()].copy()

# ---------- margin PMF by expected margin (kernel over closing spreads, keeps key numbers) ----------
pm = done[(done.season >= 2014) & (done.season <= 2025)]
mus = np.arange(-40, 40.5, 0.5); ks = np.arange(-70, 71)
def pmf_table(sub):
    """Smooth normal around the expected margin, with sigma fitted by spread size, times symmetric
    key-number multipliers estimated from real final margins. Monotone in mu, keeps 3/7/10/14 masses."""
    e = -sub.spread.values; mg = np.clip(sub.margin.values, -70, 70).astype(int); r = sub.margin.values - e
    A = np.c_[np.ones(len(e)), np.minimum(np.abs(e), 30)]
    # sigma(mu) = a + b*|mu| fitted on squared residuals
    coef = np.linalg.lstsq(A, r ** 2, rcond=None)[0]
    sig = lambda mu: np.sqrt(max(120.0, coef[0] + coef[1] * min(abs(mu), 30)))
    def base(mu):
        p = np.exp(-0.5 * ((ks - mu) / sig(mu)) ** 2); p[ks == 0] = 0; return p / p.sum()
    E = np.zeros(len(ks))
    for mu in e: E += base(mu)
    O = np.bincount(mg + 70, minlength=141).astype(float)
    Os = O + O[::-1]; Es = E + E[::-1]
    w = (Os + 4) / (Es + 4); w[ks == 0] = 0
    out = {}
    for mu in mus:
        p = w * np.exp(-0.5 * ((ks - mu) / sig(mu)) ** 2); p = p / p.sum()
        out[f'{mu:.1f}'] = np.round(p, 5).tolist()
    return out, {'sig_a': float(coef[0]), 'sig_b': float(coef[1]), 'w3': float(w[ks == 3][0]), 'w7': float(w[ks == 7][0]), 'w10': float(w[ks == 10][0]), 'w14': float(w[ks == 14][0])}
lo = pm[pm.total.notna() & (pm.total < 48)]; hi = pm[pm.total.notna() & (pm.total >= 48)]
PMF = {}; PINFO = {}
for nm, sub in [('all', pm), ('lo', lo), ('hi', hi)]:
    PMF[nm], PINFO[nm] = pmf_table(sub)
print('pmf info', PINFO)
def pmf_at(tab, mu):
    mu = max(-40, min(40, mu)); a = np.floor(mu * 2) / 2 + 0.0; b = min(a + 0.5, 40) + 0.0; f = 0 if b == a else (mu - a) / 0.5
    return (1 - f) * np.array(tab[f'{a:.1f}']) + f * np.array(tab[f'{b:.1f}'])
def cover(mu, L, tab):  # L = expected home margin implied by the line (= -spread)
    pM = pmf_at(tab, mu); pL = pmf_at(tab, L)
    gt = lambda p, L: p[ks > L].sum()
    at = lambda p, L: p[ks == L].sum() if float(L).is_integer() else 0.0
    push = at(pM, L); push0 = at(pL, L)
    hcov = (1 - push0) / 2 + gt(pM, L) - gt(pL, L)
    hcov = min(.995, max(.005, hcov)); return hcov, push, max(.005, 1 - hcov - push)
# key numbers in CFB
kn = pm.margin.abs().value_counts(normalize=True).sort_index()
key = {int(k): round(100 * v, 2) for k, v in kn.items() if k in (1, 2, 3, 4, 6, 7, 8, 10, 14, 17, 21, 24, 28)}
print('share of games decided by:', key)

# ---------- walk-forward weights for candidate signals (pooled regular wk6+ and postseason) ----------
CANDS = ['d_st', 'x_rest_post', 'x_move']
done['x_rest_post'] = np.where(done.post, done.x_rest.clip(-21, 21), 0)
done['x_move'] = done.x_move.fillna(0)
done['d_st'] = done.d_st.fillna(0)
done['x_rest_post'] = done.x_rest_post.fillna(0)
W = {}
done['proj'] = np.nan
for s in range(2017, 2027):
    tr = done[(done.season < s) & ((done.week >= 6) | done.post)]
    w = {}
    for c in CANDS:
        d = tr[tr[c] != 0]
        r = st.linregress(d[c], d['cov']); t = r.slope / r.stderr
        # shrink: keep weight only when the past evidence is at least t>=1.5, scale by t^2/(t^2+4)
        w[c] = float(r.slope * (t * t / (t * t + 4))) if abs(t) >= 1.5 else 0.0
    W[s] = w
    te = done.season == s
    done.loc[te, 'proj'] = done.loc[te, 'mkt'] + sum(w[c] * done.loc[te, c] for c in CANDS)
print('weights by season:', json.dumps({k: {c: round(v, 3) for c, v in w.items()} for k, w in W.items()}, indent=0))

def ev_eval(df):
    rows = []
    for _, g in df.iterrows():
        tab = PMF['lo'] if (pd.notna(g.total) and g.total < 48) else PMF['hi']
        h, p, a = cover(g.proj, g.mkt, tab)
        evh = h * (100 / 110) - a; eva = a * (100 / 110) - h
        side = 1 if evh >= eva else -1; ev = max(evh, eva)
        res = np.sign(g['cov']) * side
        rows.append((ev, res, h if side == 1 else a))
    return pd.DataFrame(rows, columns=['ev', 'res', 'p'])
post = done[done.post & done.proj.notna() & (done.season <= 2025)]
R = ev_eval(post)
def tier(ev): return 'A' if ev >= .05 else 'B' if ev >= .03 else 'Lean'
R['tier'] = R.ev.apply(tier)
out = {}
for t in ['A', 'B', 'Lean']:
    z = R[(R.tier == t) & (R.res != 0)]
    if len(z): out[t] = {'n': int(len(z)), 'win': round(100 * (z.res > 0).mean(), 1), 'roi': round(100 * ((z.res > 0) * 100 / 110 - (z.res < 0)).mean(), 1), 'avg_model_p': round(100 * z.p.mean(), 1)}
print('postseason tiers (flat -110):', out)
z = R[R.res != 0]; print('all picks', len(z), round(100 * (z.res > 0).mean(), 1))
# same rule, regular season late weeks for a bigger sample
reg = done[~done.post & done.proj.notna() & (done.week >= 6) & (done.season <= 2026)]
RR = ev_eval(reg.sample(min(4000, len(reg)), random_state=1)); RR['tier'] = RR.ev.apply(tier)
out_reg = {t: {'n': int(len(z)), 'win': round(100 * (z.res > 0).mean(), 1)} for t in ['A', 'B', 'Lean'] for z in [RR[(RR.tier == t) & (RR.res != 0)]] if len(z)}
print('regular-season tiers:', out_reg)

# ---------- CFP context facts ----------
C = done[done.cfp & (done.season <= 2025)].copy()
C['fav_cov'] = np.where(C.spread < 0, np.sign(C['cov']), -np.sign(C['cov']))
ctx = {'cfp_games': int(len(C)), 'fav_ats': f"{int((C.fav_cov>0).sum())}-{int((C.fav_cov<0).sum())}-{int((C.fav_cov==0).sum())}",
       'fav_su': f"{int(((C.spread<0)&(C.margin>0)|(C.spread>0)&(C.margin<0)).sum())}-{int(((C.spread<0)&(C.margin<0)|(C.spread>0)&(C.margin>0)).sum())}"}
fr = C[C.playoff_round_name.eq('First Round')]
ctx['first_round_home_ats'] = f"{int((fr['cov']>0).sum())}-{int((fr['cov']<0).sum())}"
ctx['first_round_home_su'] = f"{int((fr.margin>0).sum())}-{int((fr.margin<0).sum())}"
ctx['first_round_games'] = fr[['season', 'home_team', 'away_team', 'spread', 'margin']].to_dict('records')
qf = C[C.playoff_round_name.eq('Quarterfinal')]
# bye team is the better seed (home designation = better seed in data)
qf_bye_cov = np.where(qf.playoff_home_seed < qf.playoff_away_seed, np.sign(qf['cov']), -np.sign(qf['cov']))
qf_bye_su = np.where(qf.playoff_home_seed < qf.playoff_away_seed, np.sign(qf.margin), -np.sign(qf.margin))
ctx['qf_bye_ats'] = f"{int((qf_bye_cov>0).sum())}-{int((qf_bye_cov<0).sum())}"; ctx['qf_bye_su'] = f"{int((qf_bye_su>0).sum())}-{int((qf_bye_su<0).sum())}"
ctx['qf_games'] = qf[['season', 'home_team', 'away_team', 'spread', 'margin', 'playoff_home_seed', 'playoff_away_seed']].to_dict('records')
P = done[done.post & (done.season >= 2015) & (done.season <= 2025)]
P['fav_cov'] = np.where(P.spread < 0, np.sign(P['cov']), -np.sign(P['cov']))
ctx['bowl_fav_ats'] = f"{int((P.fav_cov>0).sum())}-{int((P.fav_cov<0).sum())}-{int((P.fav_cov==0).sum())}"
# rest effect in postseason: team with 7+ more days of rest
rr = P[P.x_rest.abs() >= 7]
more = np.where(rr.x_rest > 0, np.sign(rr['cov']), -np.sign(rr['cov']))
ctx['rest7_ats'] = f"{int((more>0).sum())}-{int((more<0).sum())}"
print(json.dumps({k: v for k, v in ctx.items() if 'games' not in k}, indent=1))
json.dump({'pinfo': PINFO, 'pmf': PMF, 'weights': W, 'tiers_post': out, 'tiers_reg': out_reg, 'ctx': ctx, 'key': key}, open(M + 'model2.json', 'w'), default=str)
done.to_parquet(M + 'done.parquet')
