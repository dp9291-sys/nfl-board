"""Walk-forward, shrunk weights for the college-specific angles (altitude, body clock, warm team in the cold)."""
import pandas as pd, numpy as np, json
from scipy import stats as st
Z = pd.read_parquet('Z.parquet')
Z['x_body'] = Z.x_east + Z.x_westlate
# altitude rule is for true home games: an acclimated home team vs a visitor from lower ground
Z.loc[Z.neutral_site, 'x_alt'] = 0
def fit(df, col, binary):
    d = df[(df[col] != 0) & df[col].notna()]
    if binary:
        y = d['cov'] * np.sign(d[col]); m = y.mean(); t = m / (y.std(ddof=1) / np.sqrt(len(y))); slope = m
    else:
        r = st.linregress(d[col].astype(float), d['cov']); slope, t = r.slope, r.slope / r.stderr
    w = slope * t * t / (t * t + 4) if abs(t) >= 1.5 else 0.0
    return float(w), float(t), int(len(d)), float(slope)
out = {}
for col, binary, lab in [('x_alt', False, 'Altitude: visitor climbing to a home stadium 1,200 m+ (per 1,000 m climbed)'),
                         ('x_body', True, 'Body clock: early eastern kickoff for a western team, or late western kickoff for an eastern team'),
                         ('x_cold_warm', True, 'Warm-weather team at a cold outdoor site, Nov–Jan')]:
    wf = {}; oos = []
    for s in range(2018, 2027):
        w, t, n, sl = fit(Z[Z.season < s], col, binary); wf[s] = round(w, 3)
        te = Z[(Z.season == s) & (Z[col] != 0)]
        if w != 0 and len(te):
            side = np.sign(te[col]) * np.sign(w); res = np.sign(te['cov']) * side; oos += list(res[res != 0])
    w26, t26, n26, sl26 = fit(Z[Z.season < 2026], col, binary)
    wall, tall, nall, slall = fit(Z, col, binary)
    oos = np.array(oos)
    out[col] = {'label': lab, 'w': round(w26, 3), 't': round(t26, 2), 'n': n26, 'raw': round(sl26, 2), 'w_by_season': wf,
                'oos_n': int(len(oos)), 'oos_hit': round(100 * float((oos > 0).mean()), 1) if len(oos) else None,
                't_all': round(tall, 2), 'n_all': nall}
    print(col, out[col])
json.dump(out, open('angles.json', 'w'), indent=1)
