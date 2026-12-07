"""Learnings from Indiana and Tennessee, tested on all FBS games: (1) does the market overrate offence / underrate defence?
(2) does a team's recent rating trend (improving vs fading) predict covers? (3) huge favourites vs weak teams."""
import pandas as pd, numpy as np
from scipy import stats as st
X = pd.read_parquet('X.parquet'); X = X[X.completed & X.spread.notna() & X.margin.notna() & X.ok]
X['cov'] = X.margin + X.spread; X['hc'] = np.sign(X['cov'])
# (1) offence / defence split of the ratings matchup (home minus away; + = home better)
X['x_off'] = (X.epa_off_h - X.epa_off_a) * 100
X['x_def'] = -(X.epa_def_h - X.epa_def_a) * 100
X['x_def_minus_off'] = X.x_def - X.x_off  # + when home's edge is more defence than offence
# (2) rating trend: change in each team's opponent-adjusted points rating over the previous ~4 weeks
long = pd.concat([X[['season', 'date', 'home_team', 'pts_h']].rename(columns={'home_team': 'team', 'pts_h': 'pts'}),
                  X[['season', 'date', 'away_team', 'pts_a']].rename(columns={'away_team': 'team', 'pts_a': 'pts'})]).sort_values('date')
def trend(row_team, row_date, row_season, cur):
    return np.nan
long['key'] = long.team + '|' + long.season.astype(str)
tr = {}
for k, g in long.groupby('key'):
    g = g.sort_values('date'); d = g.date.values; p = g.pts.values
    for i in range(len(g)):
        j = np.searchsorted(d, d[i] - np.timedelta64(27, 'D'), side='right') - 1
        tr[(k, d[i])] = p[i] - p[j] if j >= 0 and i - j >= 2 else np.nan
X['tr_h'] = [tr.get((h + '|' + str(s), d), np.nan) for h, s, d in zip(X.home_team, X.season, X.date.values)]
X['tr_a'] = [tr.get((a + '|' + str(s), d), np.nan) for a, s, d in zip(X.away_team, X.season, X.date.values)]
X['x_trend'] = X.tr_h - X.tr_a
def test(df, col):
    d = df[df[col].notna() & (df[col] != 0)]
    r = st.linregress(d[col], d['cov']); t = r.slope / r.stderr
    nz = d[d.hc != 0]; q = nz[col].abs().quantile(2 / 3); top = nz[nz[col].abs() >= q]
    return {'n': len(d), 'slope': round(r.slope, 3), 't': round(t, 2), 'hit': round(100 * np.mean(np.sign(nz[col]) == nz.hc), 1), 'top3': round(100 * np.mean(np.sign(top[col]) == top.hc), 1)}
reg_pre = X[~X.post & (X.week >= 6) & (X.season <= 2025)]; reg26 = X[~X.post & (X.week >= 6) & (X.season == 2026)]; post = X[X.post & (X.season <= 2025)]
for col in ['x_off', 'x_def', 'x_def_minus_off', 'x_trend']:
    print(f'{col:16s} reg 2015-25 {test(reg_pre, col)}\n{"":16s} reg 2026    {test(reg26, col)}\n{"":16s} postseason  {test(post, col)}')
# multivariate: are offence and defence edges priced differently?
d = reg_pre.dropna(subset=['x_off', 'x_def'])
import numpy.linalg as la
A = np.c_[np.ones(len(d)), d.x_off, d.x_def]; b, res, *_ = la.lstsq(A, d['cov'], rcond=None)
e = d['cov'] - A @ b; s2 = (e @ e) / (len(d) - 3); se = np.sqrt(np.diag(s2 * la.inv(A.T @ A)))
print('joint (reg 2015-25): off coef', round(b[1], 3), 't', round(b[1] / se[1], 2), '| def coef', round(b[2], 3), 't', round(b[2] / se[2], 2))
# (3) huge favourites
for lo, hi in [(14, 21), (21, 28), (28, 35), (35, 70)]:
    z = X[~X.post & (X.spread.abs() >= lo) & (X.spread.abs() < hi)]
    fc = np.where(z.spread < 0, z.hc, -z.hc); fc = fc[fc != 0]
    print(f'favourites {lo}-{hi}: {int((fc>0).sum())}-{int((fc<0).sum())} ({round(100*(fc>0).mean(),1)}%)')
# CFP teams' current trend values
cur = X[(X.season == 2026)]
last = {}
for t in ['Georgia', 'Utah', 'Notre Dame', 'Wake Forest', 'Texas', 'Tennessee', 'Miami', 'BYU', 'Indiana', 'Texas Tech', 'Iowa', 'Boise State']:
    s = long[(long.team == t) & (long.season == 2026)].sort_values('date')
    last[t] = round(float(s.pts.iloc[-1] - s.pts.iloc[max(0, len(s) - 5)]), 1)
print('rating change over last ~4 games:', last)
X[['game_id', 'x_off', 'x_def', 'x_def_minus_off', 'x_trend']].to_parquet('it_feats.parquet')
