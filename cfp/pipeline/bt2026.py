"""Replay the board's rules over the 2026 regular season (incl. conference title games) for the 12 CFP teams.
Projection = closing line + 0.0722 x ST gap (walk-forward ratings) + college angles; rest is postseason-only so 0 here.
Every game gets a pick (higher EV at -110); tiers A >= 5%, B 3-5%, Lean otherwise."""
import pandas as pd, numpy as np, json
X = pd.read_parquet('X.parquet'); Z = pd.read_parquet('Z.parquet')[['game_id', 'x_alt', 'x_cold_warm', 'x_east', 'x_westlate', 'neutral_site']]
D = json.load(open('/home/claude/board/cfp.json')); W = D['weights']
m2 = json.load(open('model2.json')); PMF = m2['pmf']; ks = np.arange(-70, 71)
def pmf_at(tab, mu):
    mu = max(-40, min(40, mu)); a = np.floor(mu * 2) / 2 + 0.0; b = min(a + 0.5, 40) + 0.0; f = 0 if b == a else (mu - a) / 0.5
    return (1 - f) * np.array(tab[f'{a:.1f}']) + f * np.array(tab[f'{b:.1f}'])
def cover(mu, L, tab):
    pM = pmf_at(tab, mu); pL = pmf_at(tab, L)
    gt = lambda p, L: p[ks > L].sum(); at = lambda p, L: p[ks == L].sum() if float(L).is_integer() else 0.0
    push = at(pM, L); push0 = at(pL, L); h = (1 - push0) / 2 + gt(pM, L) - gt(pL, L); h = min(.995, max(.005, h)); return h, push, max(.005, 1 - h - push)
CFP = list(D['teams'])
g = X[(X.season == 2026) & X.completed & X.spread.notna() & X.margin.notna() & ~X.post].merge(Z, on='game_id', how='left')
g['x_body'] = (g.x_east.fillna(0) + g.x_westlate.fillna(0)); g.loc[g.neutral_site_x, 'x_alt'] = 0
for c in ['x_alt', 'x_cold_warm', 'd_st']: g[c] = g[c].fillna(0)
def run(df, st=True, ang=True, trust=0.0):
    rows = []
    for r in df.itertuples():
        mkt = -r.spread
        adj = (W['st'] * r.d_st if st else 0) + ((W['alt'] * r.x_alt + W['body'] * r.x_body + W['cold'] * r.x_cold_warm) if ang else 0)
        R = r.stats if pd.notna(r.stats) else mkt
        proj = mkt + trust * (R - mkt) + adj
        tab = PMF['lo'] if (pd.notna(r.total) and r.total < 48) else PMF['hi']
        h, p, a = cover(proj, mkt, tab); evh = h / 1.1 - a; eva = a / 1.1 - h
        side = 1 if evh >= eva else -1; ev = max(evh, eva); res = np.sign(r.margin + r.spread) * side
        rows.append({'game_id': r.game_id, 'home': r.home_team, 'away': r.away_team, 'spread': r.spread, 'margin': r.margin, 'proj': proj, 'adj': adj,
                     'pick': r.home_team if side == 1 else r.away_team, 'ev': ev, 'res': res, 'tier': 'A' if ev >= .05 else 'B' if ev >= .03 else 'Lean', 'week': r.week, 'notes': r.notes})
    return pd.DataFrame(rows)
def rec(s):
    w, l, p = int((s > 0).sum()), int((s < 0).sum()), int((s == 0).sum()); return f"{w}-{l}" + (f"-{p}" if p else ''), (round(100 * w / (w + l), 1) if w + l else None), w, l
cfpg = g[g.home_team.isin(CFP) | g.away_team.isin(CFP)]
print('2026 regular-season games involving a CFP team with a closing line:', len(cfpg), ' (all FBS games:', len(g), ')')
B = run(cfpg)
print('Model, all CFP-team games:', rec(B.res)[:2], ' by tier:', {t: rec(B[B.tier == t].res)[:2] for t in ['A', 'B', 'Lean']})
print('Games where the model moved off the market by 0.5+ pts:', rec(B[B.adj.abs() >= .5].res)[:2], 'n', int((B.adj.abs() >= .5).sum()))
# per team
rows = []
for t in CFP:
    s = B[(B.home == t) | (B.away == t)]
    on = s[s.pick == t]; off = s[s.pick != t]
    team_cov = np.where(s.home == t, np.sign(s.margin + s.spread), -np.sign(s.margin + s.spread))
    tcm = np.where(s.home == t, s.margin + s.spread, -(s.margin + s.spread))
    rows.append({'team': t, 'games': len(s), 'model': rec(s.res)[0], 'model_pct': rec(s.res)[1], 'picked_team': rec(on.res)[0], 'picked_opp': rec(off.res)[0],
                 'team_ats': rec(pd.Series(team_cov))[0], 'avg_cover': round(float(np.mean(tcm)), 1), 'nonlean': int((s.tier != 'Lean').sum()),
                 'big_adj': rec(s[s.adj.abs() >= .5].res)[0]})
T = pd.DataFrame(rows); print(T.to_string())
# variants on CFP-team games and on all FBS 2026 games
V = {}
for nm, kw in [('market only', dict(st=False, ang=False)), ('board (ST + angles)', {}), ('ST only', dict(ang=False)), ('angles only', dict(st=False)),
               ('board + ratings trust 0.25', dict(trust=.25)), ('board + ratings trust 0.5', dict(trust=.5)), ('ratings line alone (trust 1)', dict(st=False, ang=False, trust=1.0))]:
    a = run(cfpg, **kw); b = run(g, **kw)
    V[nm] = {'cfp': rec(a.res)[:2], 'cfp_moved': rec(a[(a.proj + a.spread).abs() >= .5].res)[:2], 'fbs': rec(b.res)[:2], 'fbs_moved': rec(b[(b.proj + b.spread).abs() >= .5].res)[:2], 'n_fbs_moved': int(((b.proj + b.spread).abs() >= .5).sum())}
for k, v in V.items(): print(f'{k:30s}', v)
B.to_parquet('bt2026.parquet'); T.to_csv('bt2026_teams.csv', index=False); json.dump(V, open('bt2026_variants.json', 'w'))
