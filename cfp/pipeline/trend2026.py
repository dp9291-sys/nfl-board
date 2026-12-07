"""Current rating trend for CFP teams: latest points rating minus the pre-game rating at each team's last game on/before Nov 21."""
import pandas as pd, pickle, json
X = pd.read_parquet('X.parquet'); snap = pickle.load(open('snaps2026.pkl', 'rb')); S = snap[sorted(snap)[-1]]
cfp = json.load(open('/home/claude/board/cfp.json'))['teams'].keys()
long = pd.concat([X[['season', 'date', 'home_team', 'pts_h']].rename(columns={'home_team': 'team', 'pts_h': 'pts'}), X[['season', 'date', 'away_team', 'pts_a']].rename(columns={'away_team': 'team', 'pts_a': 'pts'})])
long = long[long.season == 2026]; cut = pd.Timestamp('2026-11-21', tz='UTC')
tr = {t: round(float(S['pts'][t] - long[(long.team == t) & (long.date <= cut)].sort_values('date').pts.iloc[-1]), 1) for t in cfp}
json.dump(tr, open('trend2026.json', 'w')); print(tr)
