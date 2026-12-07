"""Walk-forward opponent-adjusted ratings. For every game, ratings use only plays/games played on earlier days.
Output: features.parquet with one row per FBS game (home perspective) + team rating snapshots for the current season.
"""
import pandas as pd, numpy as np, scipy.sparse as sp
from sklearn.linear_model import Ridge
import warnings; warnings.filterwarnings('ignore')
M = '/home/claude/model/'
G = pd.read_parquet(M + 'games.parquet')
T = pd.read_parquet(M + 'teamgames.parquet')
gd = G[['game_id', 'date', 'season', 'home_team', 'away_team', 'neutral_site', 'home_points', 'away_points', 'completed']]
T = T.merge(gd, on=['game_id'], how='inner', suffixes=('', '_g'))
T['is_home'] = np.where(T.neutral_site, 0, np.where(T.pos_team == T.home_team, 1, -1))
T['day'] = T.date.dt.tz_convert('America/New_York').dt.normalize()
G['day'] = G.date.dt.tz_convert('America/New_York').dt.normalize()

STATS = ['epa', 'sr', 'epa_pass', 'epa_rush', 'epa_early', 'expl', 'succ_epa', 'havoc', 'pts_per_opp', 'start_ytg', 'to_lost', 'pass_rate', 'sack', 'st_net', 'plays']
ALPHA = {'pts': 1.0}
PRIOR_W = 0.35

def fit_offdef(rows, stat, teams, w):
    idx = {t: i for i, t in enumerate(teams)}; n = len(teams)
    r = rows[rows[stat].notna()]
    ww = w.loc[r.index].values
    i = np.arange(len(r))
    o = r.pos_team.map(idx).values; d = r.def_pos_team.map(idx).values
    X = sp.csr_matrix((np.r_[np.ones(len(r)), np.ones(len(r))], (np.r_[i, i], np.r_[o, n + d])), shape=(len(r), 2 * n))
    X = sp.hstack([X, sp.csr_matrix(r.is_home.values.reshape(-1, 1).astype(float))]).tocsr()
    m = Ridge(alpha=ALPHA.get(stat, 1.5), fit_intercept=True).fit(X, r[stat].values, sample_weight=ww)
    return dict(zip(teams, m.coef_[:n])), dict(zip(teams, m.coef_[n:2 * n])), m.intercept_, m.coef_[-1]

def fit_pts(games, teams, w):
    idx = {t: i for i, t in enumerate(teams)}; n = len(teams)
    i = np.arange(len(games))
    h = games.home_team.map(idx).values; a = games.away_team.map(idx).values
    X = sp.csr_matrix((np.r_[np.ones(len(games)), -np.ones(len(games))], (np.r_[i, i], np.r_[h, a])), shape=(len(games), n))
    X = sp.hstack([X, sp.csr_matrix((~games.neutral_site.values).astype(float).reshape(-1, 1))]).tocsr()
    y = np.clip(games.home_points - games.away_points, -38, 38).values
    pri = np.array([TAL.get(t, TAL_LOW) for t in teams])
    base = KT * (pri[h] - pri[a])
    m = Ridge(alpha=ALPHA['pts'], fit_intercept=False).fit(X, y - base, sample_weight=w.loc[games.index].values)
    return dict(zip(teams, m.coef_[:n] + KT * pri)), m.coef_[-1]

feat_rows = []; snaps = {}
TL_ALL = pd.concat([pd.read_parquet(f'/home/claude/data/cfb_team_talent_{y}.parquet') for y in range(2013, 2027)])
KT = 0.035  # points per talent-composite point (fit below is a light prior only)

for season in range(2015, 2027):
    Gs = G[(G.season == season)]
    days = sorted(Gs.day.unique())
    # rating cutoffs: one per game day
    hist_T = T[(T.season >= season - 1)]
    hist_G = G[(G.season >= season - 1) & G.completed & G.home_points.notna()]
    for day in days:
        todays = Gs[Gs.day == day]
        tr = hist_T[hist_T.day < day]; gr = hist_G[hist_G.day < day]
        if len(tr) < 200: continue
        age = (day - tr.day).dt.days
        wt = np.where(tr.season == season, np.exp(-age / 120.0), PRIOR_W * np.exp(-age / 365.0))
        wt = pd.Series(wt, index=tr.index)
        ageg = (day - gr.day).dt.days
        wg = pd.Series(np.where(gr.season == season, np.exp(-ageg / 120.0), PRIOR_W * np.exp(-ageg / 365.0)), index=gr.index)
        tl = TL_ALL[TL_ALL.season == season]
        nm = dict(zip(G.home_id, G.home_team)); nm.update(dict(zip(G.away_id, G.away_team)))
        TAL = {nm.get(i): v for i, v in zip(tl.team_id, tl.talent_composite) if nm.get(i)}
        TAL_LOW = np.nanpercentile(list(TAL.values()), 10) if TAL else 0
        teams = sorted(set(tr.pos_team) | set(tr.def_pos_team) | set(gr.home_team) | set(gr.away_team) | set(todays.home_team) | set(todays.away_team))
        R = {}
        for s in STATS:
            R[s] = fit_offdef(tr, s, teams, wt)
        pr, hfa = fit_pts(gr, teams, wg)
        # current-season games played & ST per game (raw, current season only)
        cur = tr[tr.season == season]
        ngames = cur.groupby('pos_team').game_id.nunique()
        for _, g in todays.iterrows():
            h, a = g.home_team, g.away_team
            row = {'game_id': g.game_id, 'pts_h': pr.get(h, 0), 'pts_a': pr.get(a, 0), 'hfa_fit': hfa,
                   'gp_h': ngames.get(h, 0), 'gp_a': ngames.get(a, 0)}
            for s in STATS:
                off, de, c, ha = R[s]
                row[f'{s}_off_h'] = off.get(h, 0); row[f'{s}_def_h'] = de.get(h, 0)
                row[f'{s}_off_a'] = off.get(a, 0); row[f'{s}_def_a'] = de.get(a, 0)
            feat_rows.append(row)
        if season == 2026:
            snaps[str(day.date())] = {'pts': pr, 'R': {s: (R[s][0], R[s][1]) for s in STATS}}
    print(season, len(feat_rows), flush=True)
F = pd.DataFrame(feat_rows)
F.to_parquet(M + 'features.parquet')
import pickle; pickle.dump(snaps, open(M + 'snaps2026.pkl', 'wb'))
