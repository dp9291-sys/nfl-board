"""Build one row per FBS game 2013-2026 with results and market lines (home perspective).
spread_* columns are the HOME team's spread in sportsbook form (negative = home favoured).
"""
import pandas as pd, numpy as np
D = '/home/claude/data/'

# ---- schedules ----
S = []
for y in range(2013, 2027):
    s = pd.read_parquet(f'{D}sch2/s_{y}.parquet')
    s = s[(s.home_division == 'fbs') | (s.away_division == 'fbs')]
    s = s[s.season_type.isin(['regular', 'postseason'])]
    S.append(s)
S = pd.concat(S, ignore_index=True)
S['date'] = pd.to_datetime(S.start_date, utc=True)
keep = ['game_id', 'season', 'week', 'season_type', 'date', 'completed', 'neutral_site', 'conference_game', 'venue_id', 'venue',
        'home_id', 'home_team', 'home_conference', 'home_division', 'home_points', 'away_id', 'away_team', 'away_conference',
        'away_division', 'away_points', 'notes', 'playoff_round_name', 'playoff_home_seed', 'playoff_away_seed', 'playoff_bowl_name',
        'home_rank', 'away_rank']
S = S[keep].drop_duplicates('game_id')

# ---- multi-book lines (2006-2025) ----
b = pd.read_parquet(f'{D}cfb_line_odds.parquet')
b = b[b.game_id.notna()].copy()
b['game_id'] = b.game_id.astype('int64')
# map each abbreviation to a team id: the id it co-occurs with most often
cand = pd.concat([b[['abbr', 'home_team_id']].rename(columns={'home_team_id': 'tid'}),
                  b[['abbr', 'away_team_id']].rename(columns={'away_team_id': 'tid'})])
cand = cand.drop_duplicates().merge(b[['abbr', 'game_id']].drop_duplicates(), on='abbr')
# count over games where abbr appears with tid among the two teams
g2 = b[['game_id', 'home_team_id', 'away_team_id']].drop_duplicates('game_id')
ab = b[['abbr', 'game_id']].drop_duplicates().merge(g2, on='game_id')
cnt = pd.concat([ab[['abbr', 'home_team_id']].rename(columns={'home_team_id': 'tid'}),
                 ab[['abbr', 'away_team_id']].rename(columns={'away_team_id': 'tid'})]).value_counts().reset_index(name='n')
cnt = cnt.sort_values('n', ascending=False).drop_duplicates('abbr')
amap = dict(zip(cnt.abbr, cnt.tid))
b['tid'] = b.abbr.map(amap)
b['is_home'] = b.tid == b.home_team_id
b['is_away'] = b.tid == b.away_team_id
ok = b[b.is_home | b.is_away]

sp = ok[ok.market_type == 'spread'].copy()
sp['hline'] = np.where(sp.is_home, sp.lines, -sp.lines)
sp['hopen'] = np.where(sp.is_home, sp.opening_lines, -sp.opening_lines)
sp['hodds'] = np.where(sp.is_home, sp.odds, np.nan)
per_book = sp.groupby(['game_id', 'book']).agg(hline=('hline', 'median'), hopen=('hopen', 'median')).reset_index()
cons = per_book.groupby('game_id').agg(spread_close=('hline', 'median'), spread_open=('hopen', 'median'),
                                       n_books=('book', 'nunique')).reset_index()
pin = per_book[per_book.book.str.upper().str.contains('PINNACLE')].groupby('game_id').hline.median().rename('spread_pin')
cons = cons.merge(pin, on='game_id', how='left')
tot = ok[ok.market_type == 'total'].groupby('game_id').lines.median().rename('total_close')
topen = ok[ok.market_type == 'total'].groupby('game_id').opening_lines.median().rename('total_open')
cons = cons.merge(tot, on='game_id', how='left').merge(topen, on='game_id', how='left')

# ---- ESPN single line (good from 2023) ----
E = []
for y in range(2013, 2027):
    e = pd.read_parquet(f'{D}betting_{y}.parquet')[['game_id', 'home_team_spread', 'over_under']]
    E.append(e)
E = pd.concat(E).drop_duplicates('game_id').rename(columns={'home_team_spread': 'spread_espn', 'over_under': 'total_espn'})

G = S.merge(cons, on='game_id', how='left').merge(E, on='game_id', how='left')
# sanity: drop multi-book consensus where it disagrees in sign/size wildly with ESPN (mapping error)
bad = G.spread_close.notna() & G.spread_espn.notna() & ((G.spread_close - G.spread_espn).abs() > 7)
print('multi-book vs ESPN disagreements >7 pts:', bad.sum(), 'of', (G.spread_close.notna() & G.spread_espn.notna()).sum())
G.loc[bad, ['spread_close', 'spread_open', 'spread_pin']] = np.nan
G['spread'] = G.spread_close.fillna(G.spread_espn)
G['total'] = G.total_close.fillna(G.total_espn)
G['margin'] = G.home_points - G.away_points
G = G.sort_values('date').reset_index(drop=True)
G.to_parquet('/home/claude/model/games.parquet')
c = G[G.completed == True]
print(c.groupby(['season', 'season_type']).apply(lambda x: pd.Series({'n': len(x), 'line': x.spread.notna().sum(), 'open': x.spread_open.notna().sum(), 'pin': x.spread_pin.notna().sum()})).unstack())
# check line quality: corr of spread with margin
m = c.dropna(subset=['spread', 'margin'])
print('corr(-spread, margin)=', np.corrcoef(-m.spread, m.margin)[0, 1], ' MAE', (m.margin + m.spread).abs().mean())
