"""College-specific angles vs the closing spread: altitude, travel, time zones/body clock, brand teams,
big favourites/backdoor, conference, pace. Regular season (large sample) and postseason."""
import pandas as pd, numpy as np, json
from zoneinfo import ZoneInfo
from scipy import stats as st
import warnings; warnings.filterwarnings('ignore')
D = '/home/claude/data/'; M = '/home/claude/model/'
T = pd.concat([pd.read_parquet(f'{D}team_info_{y}.parquet').assign(season=y) for y in range(2014, 2027)])
T['elevation']=pd.to_numeric(T.elevation,errors='coerce'); T['latitude']=pd.to_numeric(T.latitude,errors='coerce'); T['longitude']=pd.to_numeric(T.longitude,errors='coerce')
home_loc = T.dropna(subset=['latitude']).sort_values('season').drop_duplicates('team_id', keep='last').set_index('team_id')[['latitude', 'longitude', 'timezone', 'elevation', 'dome']]
V = T.dropna(subset=['venue_id', 'latitude']).drop_duplicates('venue_id', keep='last').set_index('venue_id')[['venue_name', 'latitude', 'longitude', 'timezone', 'elevation', 'dome']]
# bowl / neutral venues not in team records (lat, lon, tz, elevation m, dome)
EXTRA = {'Camping World Stadium': (28.539, -81.403, 'America/New_York', 30, False), 'Caesars Superdome': (29.951, -90.081, 'America/Chicago', 2, True),
 'Mercedes-Benz Superdome': (29.951, -90.081, 'America/Chicago', 2, True), 'Cramton Bowl': (32.369, -86.296, 'America/Chicago', 70, False),
 'State Farm Stadium': (33.528, -112.263, 'America/Phoenix', 330, True), 'University of Phoenix Stadium': (33.528, -112.263, 'America/Phoenix', 330, True),
 'AT&T Stadium': (32.748, -97.093, 'America/Chicago', 180, True), 'Bank of America Stadium': (35.226, -80.853, 'America/New_York', 230, False),
 'EverBank Stadium': (30.324, -81.637, 'America/New_York', 5, False), 'TIAA Bank Field': (30.324, -81.637, 'America/New_York', 5, False),
 'EverBank Field': (30.324, -81.637, 'America/New_York', 5, False), 'Qualcomm Stadium': (32.783, -117.120, 'America/Los_Angeles', 25, False),
 'SDCCU Stadium': (32.783, -117.120, 'America/Los_Angeles', 25, False), 'Yankee Stadium': (40.829, -73.926, 'America/New_York', 15, False),
 'Mercedes-Benz Stadium': (33.755, -84.401, 'America/New_York', 300, True), 'Georgia Dome': (33.758, -84.401, 'America/New_York', 300, True),
 'Ford Field': (42.340, -83.046, 'America/Detroit', 180, True), 'Independence Stadium': (32.476, -93.792, 'America/Chicago', 60, False),
 'NRG Stadium': (29.685, -95.411, 'America/Chicago', 15, True), 'Chase Field': (33.445, -112.067, 'America/Phoenix', 330, True),
 'Thomas A. Robinson National Stadium': (25.06, -77.37, 'America/Nassau', 5, False), 'Toyota Stadium': (33.155, -96.835, 'America/Chicago', 200, False),
 'Ladd Peebles Stadium': (30.686, -88.083, 'America/Chicago', 10, False), 'Sam Boyd Stadium': (36.087, -115.017, 'America/Los_Angeles', 560, False),
 'Legion Field': (33.512, -86.842, 'America/Chicago', 180, False), "Levi's Stadium": (37.403, -121.970, 'America/Los_Angeles', 5, False),
 'SoFi Stadium': (33.953, -118.339, 'America/Los_Angeles', 30, True), 'Aloha Stadium': (21.373, -157.930, 'Pacific/Honolulu', 10, False),
 'Cotton Bowl': (32.780, -96.760, 'America/Chicago', 140, False), 'Tropicana Field': (27.768, -82.653, 'America/New_York', 10, True),
 'Allegiant Stadium': (36.091, -115.184, 'America/Los_Angeles', 620, True), 'Protective Stadium': (33.528, -86.817, 'America/Chicago', 180, False),
 'Lucas Oil Stadium': (39.760, -86.164, 'America/Indiana/Indianapolis', 220, True), 'M&T Bank Stadium': (39.278, -76.623, 'America/New_York', 10, False),
 'Nissan Stadium': (36.166, -86.771, 'America/Chicago', 130, False), 'Fenway Park': (42.346, -71.097, 'America/New_York', 5, False),
 'Petco Park': (32.707, -117.157, 'America/Los_Angeles', 5, False), 'Exploria Stadium': (28.541, -81.389, 'America/New_York', 30, False),
 'Raymond James Stadium': (27.976, -82.503, 'America/New_York', 10, False), 'Hard Rock Stadium': (25.958, -80.239, 'America/New_York', 3, False),
 'Rose Bowl': (34.161, -118.168, 'America/Los_Angeles', 250, False), 'Lincoln Financial Field': (39.901, -75.167, 'America/New_York', 10, False),
 'Gillette Stadium': (42.091, -71.264, 'America/New_York', 90, False), 'Navy-Marine Corps Memorial Stadium': (38.985, -76.506, 'America/New_York', 10, False),
 'RFK Stadium': (38.890, -76.972, 'America/New_York', 10, False), 'Sun Bowl Stadium': (31.773, -106.508, 'America/Denver', 1170, False),
 'Albertsons Stadium': (43.603, -116.196, 'America/Boise', 823, False), 'Arizona Stadium': (32.229, -110.949, 'America/Phoenix', 740, False),
 'Simmons Bank Liberty Stadium': (35.121, -89.977, 'America/Chicago', 80, False), 'Liberty Bowl Memorial Stadium': (35.121, -89.977, 'America/Chicago', 80, False),
 'Amon G. Carter Stadium': (32.710, -97.368, 'America/Chicago', 190, False), 'FBC Mortgage Stadium': (28.608, -81.193, 'America/New_York', 20, False)}
G = pd.read_parquet(M + 'games.parquet')
X = pd.read_parquet(M + 'X.parquet')[['game_id', 'd_plays', 'tot_pace', 'post', 'cfp']]
G = G.merge(X, on='game_id', how='left')
G = G[(G.season >= 2015) & G.spread.notna() & G.margin.notna() & G.completed]

def vloc(r):
    if r.venue_id in V.index: v = V.loc[r.venue_id]; return v.latitude, v.longitude, v.timezone, v.elevation, bool(v.dome) if pd.notna(v.dome) else False
    if r.venue in EXTRA: return EXTRA[r.venue]
    if not r.neutral_site and r.home_id in home_loc.index: h = home_loc.loc[r.home_id]; return h.latitude, h.longitude, h.timezone, h.elevation, bool(h.dome) if pd.notna(h.dome) else False
    return (np.nan,) * 5
def hav(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, (a1, o1, a2, o2)); d = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(d))
def off(tz, when):
    try: return when.astimezone(ZoneInfo(tz)).utcoffset().total_seconds() / 3600
    except Exception: return np.nan
rows = []
for r in G.itertuples():
    lat, lon, tz, el, dome = vloc(r)
    if pd.isna(lat): continue
    f = {'game_id': r.game_id}
    when = r.date.to_pydatetime(); vo = off(tz, when)
    for side, tid in (('h', r.home_id), ('a', r.away_id)):
        if tid not in home_loc.index: f = None; break
        hl = home_loc.loc[tid]; to = off(hl.timezone, when)
        f[f'dist_{side}'] = hav(hl.latitude, hl.longitude, lat, lon)
        f[f'tz_{side}'] = vo - to  # + = playing east of home
        f[f'elev_{side}'] = (0 if pd.isna(el) else float(el)) - (0 if pd.isna(hl.elevation) else float(hl.elevation))
        f[f'homeelev_{side}'] = 0 if pd.isna(hl.elevation) else float(hl.elevation)
        kick_body = (when.astimezone(ZoneInfo(hl.timezone)).hour + when.astimezone(ZoneInfo(hl.timezone)).minute / 60)
        f[f'early_{side}'] = float(kick_body < 11.5)     # 'noon ET' game felt at 9 a.m. by a west-coast team
        f[f'late_{side}'] = float(kick_body >= 21.5)     # 10:30 p.m. body-clock kickoffs for eastern teams out west
        f[f'warm_{side}'] = float(hl.latitude < 33.5)
    if f is None: continue
    f['venue_elev'] = 0 if pd.isna(el) else float(el); f['venue_lat'] = lat; f['dome'] = dome; f['month'] = when.month
    rows.append(f)
F = pd.DataFrame(rows)
Z = G.merge(F, on='game_id')
Z['cov'] = Z.margin + Z.spread; Z['home_cov'] = np.sign(Z['cov'])
# signals: positive favours the HOME side
Z['x_alt'] = (np.maximum(0, Z.venue_elev - Z.homeelev_a) - np.maximum(0, Z.venue_elev - Z.homeelev_h)).where(Z.venue_elev >= 1200, 0) / 1000
Z['x_dist'] = (Z.dist_a - Z.dist_h) / 1000
Z['x_tz'] = Z.tz_a.abs() - Z.tz_h.abs()
Z['x_east'] = (Z.tz_a >= 2).astype(int) * Z.early_a - (Z.tz_h >= 2).astype(int) * Z.early_h   # west team, early eastern kickoff
Z['x_westlate'] = (Z.tz_a <= -2).astype(int) * Z.late_a - (Z.tz_h <= -2).astype(int) * Z.late_h  # east team, late western kickoff
Z['x_cold_warm'] = np.where((Z.month.isin([11, 12, 1])) & (~Z.dome) & (Z.venue_lat >= 39), Z.warm_a - Z.warm_h, 0)  # warm-weather team in a cold outdoor site
BRAND = {'Alabama', 'Ohio State', 'Georgia', 'Michigan', 'Notre Dame', 'Texas', 'USC', 'Oklahoma', 'LSU', 'Penn State', 'Florida', 'Clemson', 'Oregon', 'Tennessee', 'Miami', 'Nebraska', 'Texas A&M', 'Florida State', 'Auburn'}
Z['x_brand'] = Z.home_team.isin(BRAND).astype(int) - Z.away_team.isin(BRAND).astype(int)
Z['x_brand_fav'] = np.where(Z.spread < 0, Z.home_team.isin(BRAND).astype(int), -Z.away_team.isin(BRAND).astype(int))  # brand-name favourite
Z['x_bigfav'] = np.where(Z.spread <= -14, 1, np.where(Z.spread >= 14, -1, 0))  # side of a 14+ favourite
Z['x_bigfav_fast'] = np.where(Z.tot_pace > Z.tot_pace.median(), Z.x_bigfav, 0)  # backdoor risk: big favourite in a fast-paced game
Z['x_sec'] = (Z.home_conference == 'SEC').astype(int) - (Z.away_conference == 'SEC').astype(int)
Z['x_b1g'] = (Z.home_conference == 'Big Ten').astype(int) - (Z.away_conference == 'Big Ten').astype(int)
SIG = {'x_alt': 'Altitude burden on the visitor (venue 1,200 m+)', 'x_dist': 'Travel distance difference', 'x_tz': 'Time zones crossed',
       'x_east': 'West team in an early eastern kickoff (body clock)', 'x_westlate': 'East team in a late western kickoff (body clock)',
       'x_cold_warm': 'Warm-weather team in a cold outdoor site', 'x_brand': 'Brand-name program (public team)', 'x_brand_fav': 'Brand-name favourite',
       'x_bigfav': 'Favourite of 14+', 'x_bigfav_fast': 'Favourite of 14+ in a fast-paced game', 'x_sec': 'SEC team', 'x_b1g': 'Big Ten team'}
def test(df, col):
    d = df[(df[col] != 0) & df[col].notna()]
    if len(d) < 25: return None
    if d[col].nunique() <= 3:  # binary side signal: mean cover margin of the flagged side
        y = d['cov'] * np.sign(d[col]); t = y.mean() / (y.std(ddof=1) / np.sqrt(len(y)))
        class _R: pass
        r = _R(); r.slope = float(y.mean())
    else:
        r = st.linregress(d[col].astype(float), d['cov']); t = r.slope / r.stderr if r.stderr > 0 else 0
    nz = d[d.home_cov != 0]; hit = float(np.mean(np.sign(nz[col]) == nz.home_cov))
    return {'n': int(len(d)), 't': round(float(t), 2), 'hit': round(100 * hit, 1), 'p': float(2 * (1 - st.norm.cdf(abs(t)))), 'slope': round(float(r.slope), 3)}
reg = Z[~Z.post.fillna(False).astype(bool)]; post = Z[Z.post.fillna(False).astype(bool) & (Z.season <= 2025)]
res = []
for k, lab in SIG.items():
    a = test(post, k); b = test(reg, k)
    e = {}
    for nm, (lo, hi) in {'15-18': (2015, 2018), '19-22': (2019, 2022), '23-26': (2023, 2026)}.items():
        z = test(reg[(reg.season >= lo) & (reg.season <= hi)], k); e[nm] = z['hit'] if z else None
    res.append({'signal': k, 'label': lab, 'post': a, 'reg': b, 'reg_eras': e})
pv = [(i, w, r[w]['p']) for i, r in enumerate(res) for w in ('post', 'reg') if r[w]]
m = len(pv); srt = sorted(pv, key=lambda x: x[2]); bh = {}
prev = 1
for rank, (i, w, p) in reversed(list(enumerate(srt, 1))):
    prev = min(prev, p * m / rank); bh[(i, w)] = prev
for i, r in enumerate(res):
    for w in ('post', 'reg'):
        if r[w]: r[w]['fdr'] = bh[(i, w)] <= 0.10
print(f'games with location: reg {len(reg)}, post {len(post)}')
for r in res:
    p, g = r['post'] or {}, r['reg'] or {}
    print(f"{r['label'][:52]:52s} POST n={p.get('n','-'):>4} t={p.get('t','-'):>6} hit={p.get('hit','-'):>5} fdr={p.get('fdr','-')} | REG n={g.get('n','-'):>5} t={g.get('t','-'):>6} hit={g.get('hit','-'):>5} slope={g.get('slope','-')} fdr={g.get('fdr','-')} eras={r['reg_eras']}")
# this year's first-round values
cur = pd.read_parquet(M + 'games.parquet'); cur = cur[cur.game_id.isin([401874295, 401874296, 401874297, 401874298])]
json.dump(res, open(M + 'niche.json', 'w'), indent=1)
Z.to_parquet(M + 'Z.parquet')
