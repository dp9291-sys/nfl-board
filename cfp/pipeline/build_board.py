"""Assemble cfp.json for the board: games, team profiles, model weights, cover-odds tables, backtest."""
import pandas as pd, numpy as np, json, pickle
from sklearn.linear_model import Ridge
import warnings; warnings.filterwarnings('ignore')
M = '/home/claude/model/'
X = pd.read_parquet(M + 'X.parquet'); A = json.load(open(M + 'analysis.json')); m2 = json.load(open(M + 'model2.json'))
done = pd.read_parquet(M + 'done.parquet')
W = m2['weights']['2026']
snap = pickle.load(open(M + 'snaps2026.pkl', 'rb')); S = snap[sorted(snap)[-1]]
G = pd.read_parquet(M + 'games.parquet')

CFP = {'Georgia': 1, 'Utah': 2, 'Notre Dame': 3, 'Wake Forest': 4, 'Texas': 5, 'Tennessee': 6, 'Miami': 7, 'BYU': 8,
       'Indiana': 9, 'Texas Tech': 10, 'Iowa': 11, 'Boise State': 12}
ODDS = {'Georgia': 'Georgia Bulldogs', 'Utah': 'Utah Utes', 'Notre Dame': 'Notre Dame Fighting Irish', 'Wake Forest': 'Wake Forest Demon Deacons',
        'Texas': 'Texas Longhorns', 'Tennessee': 'Tennessee Volunteers', 'Miami': 'Miami Hurricanes', 'BYU': 'BYU Cougars',
        'Indiana': 'Indiana Hoosiers', 'Texas Tech': 'Texas Tech Red Raiders', 'Iowa': 'Iowa Hawkeyes', 'Boise State': 'Boise State Broncos'}
# ---------- team profiles (FBS ranks) ----------
s26 = G[(G.season == 2026)]
fbs = set(s26[s26.home_division == 'fbs'].home_team) | set(s26[s26.away_division == 'fbs'].away_team)
R = S['R']; pts = pd.Series(S['pts'])
def net(stat, better_high=True):
    off = pd.Series(R[stat][0]); de = pd.Series(R[stat][1])
    return off, de
tbl = pd.DataFrame({'pts': pts})
for s in ['epa', 'sr', 'expl', 'havoc', 'pts_per_opp', 'epa_pass', 'epa_rush', 'plays', 'st_net', 'sack', 'to_lost']:
    off, de = net(s); tbl[f'{s}_off'] = off; tbl[f'{s}_def'] = de
tbl['st'] = tbl.st_net_off - tbl.st_net_def
tbl = tbl[tbl.index.isin(fbs)]
def rank(col, asc=False): return tbl[col].rank(ascending=asc, method='min').astype(int)
ranks = {'pts': rank('pts'), 'epa_off': rank('epa_off'), 'epa_def': rank('epa_def', True), 'sr_off': rank('sr_off'), 'sr_def': rank('sr_def', True),
         'expl_off': rank('expl_off'), 'expl_def': rank('expl_def', True), 'havoc_off': rank('havoc_off', True), 'havoc_def': rank('havoc_def'),
         'fin_off': rank('pts_per_opp_off'), 'fin_def': rank('pts_per_opp_def', True), 'st': rank('st'), 'pace': rank('plays_off'),
         'rush_off': rank('epa_rush_off'), 'pass_off': rank('epa_pass_off'), 'rush_def': rank('epa_rush_def', True), 'pass_def': rank('epa_pass_def', True)}
avg_pts = tbl.pts.mean()
# records, ATS, last game, close games
teams = {}
d26 = done[done.season == 2026]
for t, seed in CFP.items():
    g = s26[((s26.home_team == t) | (s26.away_team == t)) & s26.completed & s26.home_points.notna()].sort_values('date')
    mg = np.where(g.home_team == t, g.home_points - g.away_points, g.away_points - g.home_points)
    sp = np.where(g.home_team == t, g.spread, -g.spread)
    cov = mg + sp
    tl = pd.read_parquet(f'/home/claude/data/cfb_team_talent_2026.parquet')
    tid = int(g.home_id[g.home_team == t].iloc[0]) if (g.home_team == t).any() else int(g.away_id[g.away_team == t].iloc[0])
    tal = tl[tl.team_id == tid].talent_composite
    last = g.date.iloc[-1]
    conf = g.home_conference[g.home_team == t].iloc[0] if (g.home_team == t).any() else g.away_conference[g.away_team == t].iloc[0]
    games = [{'d': str(r.date.tz_convert('America/New_York').date()), 'opp': (r.away_team if r.home_team == t else r.home_team), 'site': ('N' if r.neutral_site else ('H' if r.home_team == t else 'A')),
              'pf': int(r.home_points if r.home_team == t else r.away_points), 'pa': int(r.away_points if r.home_team == t else r.home_points),
              'line': (None if pd.isna(r.spread) else float(r.spread if r.home_team == t else -r.spread)), 'note': (r.notes if isinstance(r.notes, str) else '')} for r in g.itertuples()]
    teams[t] = {'seed': seed, 'odds_name': ODDS[t], 'conf': conf, 'w': int((mg > 0).sum()), 'l': int((mg < 0).sum()),
                'ats': f"{int((cov > 0).sum())}-{int((cov < 0).sum())}" + (f"-{int((cov == 0).sum())}" if (cov == 0).sum() else ''),
                'close': f"{int(((mg > 0) & (mg <= 8)).sum())}-{int(((mg < 0) & (mg >= -8)).sum())}",
                'last_game': last.isoformat(), 'talent': round(float(tal.iloc[0]), 1) if len(tal) else None,
                'rating': round(float(tbl.pts[t] - avg_pts), 1), 'st_pg': round(float(tbl.st[t]), 2),
                'off_epa': round(float(tbl.epa_off[t]), 3), 'def_epa': round(float(tbl.epa_def[t]), 3),
                'ranks': {k: int(v[t]) for k, v in ranks.items()}, 'games': games}
# ---------- ratings line for any matchup (2026 model trained on 2015-2025) ----------
FEATS = ['d_pts', 'd_epa', 'd_sr', 'd_succ_epa', 'd_expl', 'd_epa_pass', 'd_epa_rush', 'd_epa_early', 'd_havoc', 'd_pts_per_opp', 'd_start_ytg', 'd_to_lost', 'd_sack', 'd_st', 'hfa']
tr = X[(X.season < 2026) & X.ok & X.margin.notna() & X.completed]
mu, sd = tr[FEATS].mean(), tr[FEATS].std()
rm = Ridge(alpha=50).fit((tr[FEATS] - mu) / sd, np.clip(tr.margin, -45, 45))
def feats(h, a, hfa):
    f = {}
    for s in ['epa', 'sr', 'succ_epa', 'expl', 'epa_pass', 'epa_rush', 'epa_early', 'havoc', 'pts_per_opp', 'start_ytg', 'to_lost', 'sack']:
        o, d = R[s]; f[f'd_{s}'] = (o[h] + d[a]) - (o[a] + d[h])
    o, d = R['st_net']; f['d_st'] = (o[h] - d[h]) - (o[a] - d[a])
    f['d_pts'] = S['pts'][h] - S['pts'][a]; f['hfa'] = float(hfa)
    return f
def rline(h, a, hfa):
    f = pd.DataFrame([feats(h, a, hfa)])[FEATS]
    return float(rm.predict((f - mu) / sd)[0])
# check against features used in X for first-round games
c = X[(X.season == 2026) & X.cfp]
for _, g in c.iterrows():
    print(g.home_team, round(g.stats, 2), round(rline(g.home_team, g.away_team, 1), 2), 'd_st', round(g.d_st, 2), round(feats(g.home_team, g.away_team, 1)['d_st'], 2))
ratings_pairs = {}
for h in CFP:
    for a in CFP:
        if h < a:
            ratings_pairs[f'{h}|{a}'] = round(rline(h, a, 0), 2)
# ---------- cover-odds tables (trimmed) ----------
def trim(tab):
    out = {}
    for k, v in tab.items():
        mu_ = float(k)
        if -35 <= mu_ <= 35: out[k] = [round(x, 5) for x in v[10:131]]  # margins -60..60
    return out
PMF = {'lo': trim(m2['pmf']['lo']), 'hi': trim(m2['pmf']['hi'])}
# ---------- games ----------
info = {401874295: dict(tv='ESPN', city='Provo, Utah', next='Peach Bowl QF vs No. 1 Georgia (Jan 1, 4 p.m. ET)', roof='open', elev=4550),
        401874296: dict(tv='ABC/ESPN', city='Knoxville, Tenn.', next='Cotton Bowl QF vs No. 3 Notre Dame (Jan 1, noon ET)', roof='open', elev=890),
        401874297: dict(tv='TNT/truTV/HBO Max', city='Austin, Texas', next='Rose Bowl QF vs No. 4 Wake Forest (Jan 1, 8 p.m. ET)', roof='open', elev=500),
        401874298: dict(tv='TNT/truTV/HBO Max', city='Miami Gardens, Fla.', next='Fiesta Bowl QF vs No. 2 Utah (Dec 30, 7:30 p.m. ET)', roof='open', elev=10)}
# lines as published Dec 6-7 (home spread, sportsbook form) - used until a live pull is pasted
fallback = {401874295: {'books': [{'title': 'FanDuel', 'L': 1.5, 'tot': 42.5}, {'title': 'Hard Rock Bet', 'L': 2.5, 'tot': 41.5, 'oh': 110, 'oa': -135}, {'title': 'BetOnline', 'L': 2.5, 'tot': 42}], 'open': 2.5, 'open_tot': 42.5},
            401874296: {'books': [{'title': 'FanDuel', 'L': -6.5, 'tot': 37.5}, {'title': 'Hard Rock Bet', 'L': -6.5, 'tot': 37.5}, {'title': 'BetOnline', 'L': -6.5, 'tot': 37.5}, {'title': 'Yahoo-listed book', 'L': -4.5, 'tot': 37.5}], 'open': -6.5, 'open_tot': 37.5},
            401874297: {'books': [{'title': 'FanDuel', 'L': -20.5, 'tot': 51.5}, {'title': 'Hard Rock Bet', 'L': -20.5, 'tot': 50.5}, {'title': 'BetOnline', 'L': -21, 'tot': 50}], 'open': -21.5, 'open_tot': 51.5},
            401874298: {'books': [{'title': 'FanDuel', 'L': -6.5, 'tot': 63.5}, {'title': 'Hard Rock Bet', 'L': -6.5, 'tot': 64.5}, {'title': 'BetOnline', 'L': -6.5, 'tot': 65.5}], 'open': -6.5, 'open_tot': 63.5}}
games = []
for _, g in c.iterrows():
    gid = int(g.game_id); fb = fallback[gid]
    games.append({'game_id': str(gid), 'round': 'First Round', 'kickoff': pd.Timestamp(g.date).isoformat(), 'venue': g.venue, 'neutral': False,
                  'home': g.home_team, 'away': g.away_team, **info[gid],
                  'rest_h': int(g.rest_h), 'rest_a': int(g.rest_a), 'x_rest': float(g.x_rest), 'd_st': round(float(g.d_st), 2),
                  'ratings_line': round(float(g.stats), 1),
                  'fallback': fb})
for gm in games:
    print(gm['away'], '@', gm['home'], gm['rest_a'], gm['rest_h'], gm['d_st'], gm['ratings_line'])
bracket = [{'bowl': 'Fiesta Bowl', 'round': 'Quarterfinal', 'date': 'Wed Dec 30, 7:30 p.m. ET', 'site': 'State Farm Stadium, Glendale, Ariz.', 'top': 'Utah', 'from': '401874298'},
           {'bowl': 'Cotton Bowl', 'round': 'Quarterfinal', 'date': 'Fri Jan 1, noon ET', 'site': 'AT&T Stadium, Arlington, Texas', 'top': 'Notre Dame', 'from': '401874296'},
           {'bowl': 'Peach Bowl', 'round': 'Quarterfinal', 'date': 'Fri Jan 1, 4 p.m. ET', 'site': 'Mercedes-Benz Stadium, Atlanta', 'top': 'Georgia', 'from': '401874295'},
           {'bowl': 'Rose Bowl', 'round': 'Quarterfinal', 'date': 'Fri Jan 1, 8 p.m. ET', 'site': 'Rose Bowl, Pasadena, Calif.', 'top': 'Wake Forest', 'from': '401874297'},
           {'bowl': 'Orange Bowl', 'round': 'Semifinal', 'date': 'Thu Jan 14, 7:30 p.m. ET', 'site': 'Hard Rock Stadium, Miami Gardens, Fla.'},
           {'bowl': 'Sugar Bowl', 'round': 'Semifinal', 'date': 'Fri Jan 15, 7:30 p.m. ET', 'site': 'Caesars Superdome, New Orleans'},
           {'bowl': 'National Championship', 'round': 'Final', 'date': 'Mon Jan 25, 7:30 p.m. ET', 'site': 'Allegiant Stadium, Las Vegas'}]
sig = [{k: v for k, v in r.items() if k in ('signal', 'label', 'n', 't', 'hit_all', 'top_hit', 'n_top', 'eras', 'reg_t', 'reg_hit', 'reg_n', 'fdr')} for r in A['signals']]
used = {'d_st': 'used (pooled evidence)', 'x_rest': 'used (postseason only)'}
for r in sig: r['verdict'] = used.get(r['signal'], 'watch' if abs(r['t']) >= 1.3 else 'no edge')
out = {'season': 2026, 'generated': '2026-12-07', 'data_through': 'conference championship weekend (Dec 5, 2026)',
       'weights': {'st': round(W['d_st'], 4), 'rest': round(W['x_rest_post'], 4)}, 'weights_by_season': m2['weights'],
       'pmf': PMF, 'teams': teams, 'games': games, 'bracket': bracket, 'ratings_pairs': ratings_pairs,
       'backtest': {'acc': A['acc'], 'signals': sig, 'tiers_post': m2['tiers_post'], 'ctx': {k: v for k, v in m2['ctx'].items()}, 'key': m2['key'], 'pinfo': m2['pinfo']}}
json.dump(out, open(M + 'cfp_base.json', 'w'), default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print('weights', out['weights'], 'size', len(json.dumps(out, default=str)))
for t, v in teams.items(): print(t, v['w'], v['l'], v['ats'], v['close'], v['rating'], v['st_pg'], v['ranks']['pts'], v['ranks']['epa_off'], v['ranks']['epa_def'], v['ranks']['st'], v['talent'])
