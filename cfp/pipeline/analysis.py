"""Stats line + signal tests against closing spreads. Focus: postseason (bowls + CFP), 2015-2025."""
import pandas as pd, numpy as np, json
from sklearn.linear_model import Ridge
from scipy import stats as st
import warnings; warnings.filterwarnings('ignore')
M = '/home/claude/model/'
D = '/home/claude/data/'
G = pd.read_parquet(M + 'games.parquet'); F = pd.read_parquet(M + 'features.parquet')
G['day'] = G.date.dt.tz_convert('America/New_York').dt.normalize()
X = G.merge(F, on='game_id', how='inner')
STATS = ['epa', 'sr', 'epa_pass', 'epa_rush', 'epa_early', 'expl', 'succ_epa', 'havoc', 'pts_per_opp', 'start_ytg', 'to_lost', 'pass_rate', 'sack', 'st_net', 'plays']
for s in STATS:
    X[f'd_{s}'] = (X[f'{s}_off_h'] + X[f'{s}_def_a']) - (X[f'{s}_off_a'] + X[f'{s}_def_h'])
X['d_pts'] = X.pts_h - X.pts_a
X['hfa'] = (~X.neutral_site).astype(float)
X['d_st'] = (X.st_net_off_h - X.st_net_def_h) - (X.st_net_off_a - X.st_net_def_a)  # team ST quality (for minus against)
X['tot_pace'] = X.plays_off_h + X.plays_def_a + X.plays_off_a + X.plays_def_h
X['post'] = X.season_type == 'postseason'
X['cfp'] = X.playoff_round_name.notna() | X.notes.fillna('').str.contains('College Football Playoff')

# ---------------- situational features from schedule history ----------------
long = pd.concat([
    G[['game_id', 'season', 'day', 'home_team', 'away_team', 'home_points', 'away_points', 'spread', 'completed']].rename(columns={'home_team': 'team', 'away_team': 'opp', 'home_points': 'pf', 'away_points': 'pa'}).assign(sgn=1),
    G[['game_id', 'season', 'day', 'away_team', 'home_team', 'away_points', 'home_points', 'spread', 'completed']].rename(columns={'away_team': 'team', 'home_team': 'opp', 'away_points': 'pf', 'home_points': 'pa'}).assign(sgn=-1)])
long = long.sort_values(['team', 'day'])
long['mg'] = long.pf - long.pa
long['cover'] = long.mg + long.spread * long.sgn  # team's cover margin
long['prev_day'] = long.groupby('team').day.shift()
long['prev_loss'] = (long.groupby('team').mg.shift() < 0).astype(float)
long['rest'] = (long.day - long.prev_day).dt.days
grp = long.groupby(['team', 'season'])
long['close_w'] = grp.mg.transform(lambda m: ((m > 0) & (m <= 8)).astype(float).shift().cumsum())
long['close_l'] = grp.mg.transform(lambda m: ((m < 0) & (m >= -8)).astype(float).shift().cumsum())
long['close_luck'] = long.close_w.fillna(0) - long.close_l.fillna(0)
long['ats_form'] = grp.cover.transform(lambda c: c.shift().rolling(4, min_periods=2).mean())
long['ats_season'] = grp.cover.transform(lambda c: c.shift().expanding().mean())
long['win_pct'] = grp.mg.transform(lambda m: (m > 0).astype(float).shift().expanding().mean())
h = long[long.sgn == 1].set_index('game_id'); a = long[long.sgn == -1].set_index('game_id')
for c in ['rest', 'prev_loss', 'close_luck', 'ats_form', 'ats_season', 'win_pct']:
    X[f'{c}_h'] = X.game_id.map(h[c]); X[f'{c}_a'] = X.game_id.map(a[c])
    X[f'x_{c}'] = X[f'{c}_h'] - X[f'{c}_a']
# talent
TL = pd.concat([pd.read_parquet(f'{D}cfb_team_talent_{y}.parquet') for y in range(2013, 2027)])
tl = TL.set_index(['season', 'team_id']).talent_composite
X['tal_h'] = [tl.get((s, i), np.nan) for s, i in zip(X.season, X.home_id)]
X['tal_a'] = [tl.get((s, i), np.nan) for s, i in zip(X.season, X.away_id)]
P5 = {'SEC', 'Big Ten', 'Big 12', 'ACC', 'Pac-12', 'FBS Independents'}
X['p5_h'] = X.home_conference.isin(P5) | X.home_team.eq('Notre Dame'); X['p5_a'] = X.away_conference.isin(P5) | X.away_team.eq('Notre Dame')
X.loc[X.home_conference.eq('FBS Independents') & ~X.home_team.isin(['Notre Dame', 'BYU']), 'p5_h'] = False
X.loc[X.away_conference.eq('FBS Independents') & ~X.away_team.isin(['Notre Dame', 'BYU']), 'p5_a'] = False

# ---------------- stats line: walk-forward ridge on rating diffs ----------------
FEATS = ['d_pts', 'd_epa', 'd_sr', 'd_succ_epa', 'd_expl', 'd_epa_pass', 'd_epa_rush', 'd_epa_early', 'd_havoc', 'd_pts_per_opp', 'd_start_ytg', 'd_to_lost', 'd_sack', 'd_st', 'hfa']
X['ok'] = X[FEATS].notna().all(axis=1) & (X.gp_h >= 3) & (X.gp_a >= 3)
X['stats'] = np.nan; coefs = {}
for s in range(2017, 2027):
    tr = X[(X.season < s) & X.ok & X.margin.notna() & X.completed]
    te = X[(X.season == s) & X.ok]
    mu, sd = tr[FEATS].mean(), tr[FEATS].std()
    m = Ridge(alpha=50).fit((tr[FEATS] - mu) / sd, np.clip(tr.margin, -45, 45))
    X.loc[te.index, 'stats'] = m.predict((te[FEATS] - mu) / sd)
    coefs[s] = dict(zip(FEATS, np.round(m.coef_ / sd.values, 4)))
X['mkt'] = -X.spread
X['gap'] = X.stats - X.mkt
X['cov'] = X.margin + X.spread  # home cover margin
X['home_cov'] = np.sign(X['cov'])

def mae(a, b): return float(np.nanmean(np.abs(a - b)))
E = X[X.stats.notna() & X.spread.notna() & X.margin.notna() & X.completed & (X.season <= 2026)]
acc = {}
for lab, sub in [('regular', E[~E.post]), ('postseason', E[E.post]), ('cfp', E[E.cfp])]:
    nz = sub[sub.home_cov != 0]
    acc[lab] = {'n': len(sub), 'mae_stats': round(mae(sub.stats, sub.margin), 2), 'mae_mkt': round(mae(sub.mkt, sub.margin), 2),
                'ats_gap': round(100 * np.mean(np.sign(nz.gap) == nz.home_cov), 1),
                'ats_gap3': round(100 * np.mean((np.sign(nz.gap) == nz.home_cov)[nz.gap.abs() >= 3]), 1), 'n_gap3': int((nz.gap.abs() >= 3).sum())}
print(json.dumps(acc, indent=1))

# ---------------- signals ----------------
X['x_dog'] = np.sign(X.spread)  # +1 when home is the underdog
X['x_move'] = X.spread_open - X.spread  # + when line moved toward home since open
X['x_tal'] = (X.tal_h - X.tal_a) / 100
X['x_g5p5'] = X.p5_h.astype(int) - X.p5_a.astype(int)
X['x_lowtot_dog'] = np.where(X.total < 48, X.x_dog, 0)
X['x_bigdog'] = np.where(X.spread.abs() >= 14, X.x_dog, 0)
X['x_pace'] = X.d_plays
X['x_tal_vs_mkt'] = X.x_tal - (X.x_tal.groupby(X.season).transform('mean'))
SIG = {
 'gap': 'Stats line minus market (all factors)',
 'd_st': 'Special teams (net ST EPA per game)',
 'd_pts': 'Opponent-adjusted scoring margin rating',
 'd_epa': 'Opponent-adjusted EPA per play',
 'd_sr': 'Opponent-adjusted success rate',
 'd_havoc': 'Havoc (sacks, TFLs, turnovers) matchup',
 'd_pts_per_opp': 'Finishing drives (points per trip inside 40)',
 'x_rest': 'Rest days difference',
 'x_prev_loss': 'Coming off a loss',
 'x_close_luck': 'One-score game luck (W minus L)',
 'x_ats_form': 'Recent ATS form (last 4)',
 'x_ats_season': 'Season ATS cover margin',
 'x_win_pct': 'Season win percentage',
 'x_tal': '247 talent composite',
 'x_dog': 'Underdog',
 'x_bigdog': 'Big underdog (14+)',
 'x_lowtot_dog': 'Underdog in low-total game (<48)',
 'x_g5p5': 'Power conference vs Group of 5',
 'x_move': 'Line move since open (follow)',
 'd_to_lost': 'Turnover-prone offense matchup',
}
def test(df, col):
    d = df[df[col].notna() & df['cov'].notna() & (df[col] != 0)]
    if len(d) < 30: return None
    x = d[col].values; y = d['cov'].values
    # partial out the market: regress cover margin on signal (no intercept beyond mean)
    r = st.linregress(x, y)
    t = r.slope / r.stderr if r.stderr > 0 else 0
    nz = d[d.home_cov != 0]
    q = nz[col].abs().quantile(2 / 3) if nz[col].nunique() > 3 else 0
    top = nz[nz[col].abs() >= q]
    hit = float(np.mean(np.sign(top[col]) == top.home_cov)) if len(top) else np.nan
    allhit = float(np.mean(np.sign(nz[col]) == nz.home_cov))
    return {'n': int(len(d)), 't': round(float(t), 2), 'slope': float(r.slope), 'p': float(2 * (1 - st.norm.cdf(abs(t)))),
            'hit_all': round(100 * allhit, 1), 'top_hit': round(100 * hit, 1), 'n_top': int(len(top))}
post = X[X.post & X.completed & X.spread.notna() & (X.season >= 2015) & (X.season <= 2025)]
late = X[~X.post & X.completed & X.spread.notna() & (X.week >= 6) & (X.season >= 2015)]
res = []
for k, lab in SIG.items():
    a = test(post, k); b = test(late, k)
    if a is None: continue
    eras = {}
    for e, (lo, hi) in {'2015-18': (2015, 2018), '2019-22': (2019, 2022), '2023-25': (2023, 2025)}.items():
        z = test(post[(post.season >= lo) & (post.season <= hi)], k)
        eras[e] = z['hit_all'] if z else None
    res.append({'signal': k, 'label': lab, **a, 'eras': eras, 'reg_t': b['t'] if b else None, 'reg_hit': b['hit_all'] if b else None, 'reg_n': b['n'] if b else None})
R = pd.DataFrame(res).sort_values('p')
m = len(R); R['rank'] = np.arange(1, m + 1); R['bh'] = R.p * m / R['rank']
R['bh'] = R.bh[::-1].cummin()[::-1]; R['fdr'] = R.bh <= 0.10
print(R[['signal', 'n', 't', 'hit_all', 'top_hit', 'n_top', 'eras', 'reg_t', 'reg_hit', 'fdr']].to_string())
X.to_parquet(M + 'X.parquet')
json.dump({'acc': acc, 'signals': R.to_dict('records'), 'coefs': coefs}, open(M + 'analysis.json', 'w'), indent=1, default=str)
