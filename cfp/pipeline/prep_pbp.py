"""Aggregate cfbfastR play-by-play into one row per team-game (offense view), garbage time removed.
Garbage time (Connelly's SP+ definition): lead > 43 in Q1, > 37 in Q2, > 27 in Q3, > 21 in Q4.
"""
import pandas as pd, numpy as np, pyarrow.parquet as pq, sys
P = '/home/claude/data/pbp/'
cols = ['game_id', 'season', 'week', 'season_type', 'pos_team', 'def_pos_team', 'period', 'play_type', 'down', 'distance',
        'yards_to_goal', 'yards_gained', 'EPA', 'success', 'score_diff_start', 'rush', 'pass', 'sack', 'int', 'fumble_vec',
        'turnover', 'kickoff_play', 'punt_play', 'fg_inds', 'scoring_opp', 'drive_id', 'drive_start_yards_to_goal', 'drive_pts',
        'penalty_flag', 'home', 'away', 'home_team_id', 'away_team_id']
out = []
for y in range(2014, 2027):
    f = pq.ParquetFile(f'{P}pbp_{y}.parquet')
    have = [c for c in cols if c in f.schema.names]
    d = f.read(columns=have).to_pandas()
    d = d[d.pos_team.notna() & d.def_pos_team.notna()]
    lead = d.score_diff_start.abs()
    garbage = ((d.period == 1) & (lead > 43)) | ((d.period == 2) & (lead > 37)) | ((d.period == 3) & (lead > 27)) | ((d.period == 4) & (lead > 21))
    st = (d.kickoff_play == 1) | (d.punt_play == 1) | (d.fg_inds == 1)
    scrim = ((d.rush == 1) | (d['pass'] == 1)) & ~st & d.EPA.notna()
    s = d[scrim & ~garbage].copy()
    s['early'] = s.down.isin([1, 2])
    s['expl'] = ((s['pass'] == 1) & (s.yards_gained >= 20)) | ((s.rush == 1) & (s.yards_gained >= 12))
    s['stuff'] = (s.rush == 1) & (s.yards_gained <= 0)
    s['havoc'] = (s.sack == 1) | (s['int'] == 1) | (s.fumble_vec == 1) | s.stuff
    s['passp'] = (s['pass'] == 1)
    s['epa_pass'] = np.where(s.passp, s.EPA, np.nan)
    s['epa_rush'] = np.where(~s.passp, s.EPA, np.nan)
    s['epa_early'] = np.where(s.early, s.EPA, np.nan)
    s['succ_epa'] = np.where(s.success == 1, s.EPA, np.nan)  # explosiveness on successful plays
    g = s.groupby(['game_id', 'pos_team', 'def_pos_team']).agg(
        plays=('EPA', 'size'), epa=('EPA', 'mean'), sr=('success', 'mean'), epa_pass=('epa_pass', 'mean'),
        epa_rush=('epa_rush', 'mean'), epa_early=('epa_early', 'mean'), expl=('expl', 'mean'), havoc=('havoc', 'mean'),
        pass_rate=('passp', 'mean'), succ_epa=('succ_epa', 'mean'), sack=('sack', 'mean')).reset_index()
    # finishing drives: points per scoring opportunity (drive reaching opp 40), non-garbage
    dr = d[~garbage & d.drive_id.notna()].groupby(['game_id', 'pos_team', 'drive_id']).agg(
        start=('drive_start_yards_to_goal', 'first'), pts=('drive_pts', 'max'), minytg=('yards_to_goal', 'min')).reset_index()
    dr['opp'] = dr.minytg <= 40
    fin = dr[dr.opp].groupby(['game_id', 'pos_team']).pts.mean().rename('pts_per_opp')
    fp = dr.groupby(['game_id', 'pos_team']).start.mean().rename('start_ytg')
    # special teams EPA (all ST plays, whole game): pos_team is the kicking/receiving team per cfbfastR convention
    stp = d[st & d.EPA.notna()]
    st_for = stp.groupby(['game_id', 'pos_team']).EPA.sum().rename('st_for')
    st_against = stp.groupby(['game_id', 'def_pos_team']).EPA.sum().rename('st_against')
    st_against.index = st_against.index.set_names(['game_id', 'pos_team'])
    g = g.merge(fin, on=['game_id', 'pos_team'], how='left').merge(fp, on=['game_id', 'pos_team'], how='left')
    g = g.merge(st_for, on=['game_id', 'pos_team'], how='left').merge(st_against, on=['game_id', 'pos_team'], how='left')
    g['st_net'] = g.st_for.fillna(0) - g.st_against.fillna(0)
    to = d.groupby(['game_id', 'pos_team']).turnover.sum().rename('to_lost')
    g = g.merge(to, on=['game_id', 'pos_team'], how='left')
    g['season'] = y
    out.append(g)
    print(y, len(g), flush=True)
    del d, s
G = pd.concat(out, ignore_index=True)
G.to_parquet('/home/claude/model/teamgames.parquet')
print(G.describe().T[['mean', 'std']])
