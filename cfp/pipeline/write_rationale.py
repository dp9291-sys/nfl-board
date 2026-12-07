"""Merge the written handicaps into cfp.json (the board's data file)."""
import json
D = json.load(open('/home/claude/model/cfp_base.json'))
for g in D['games']:
    g['fallback']['books'] = [b for b in g['fallback']['books'] if b['title'] != 'Yahoo-listed book']
W = {
 'BYU': {
  'side': 'Indiana',
  'head': 'Indiana by a hair against the consensus: a coin flip.',
  'paras': [
   'The market makes Indiana roughly a 2-point road favorite (opened −2.5; FanDuel moved to −1.5 within a day). The ratings line agrees almost exactly (Indiana by 1.2 with BYU at home), so there is no ratings gap to chase.',
   'Two college-specific forces nearly cancel. Altitude: BYU\'s stadium sits about 1,180 m (3,900 ft) above Bloomington, worth +0.8 to BYU at half weight. It\'s halved because most of its record came from this season, the same data used to find it (2021–25 alone: 131–121). Rest: BYU has been idle since Nov 28 (20 days) while Indiana played Dec 5 (13 days). The better-rested side covered 46.7% of bowl and playoff games, worth 0.9 to Indiana. Special teams are close to even. Net: the model sits about 0.2 points more bullish on Indiana than the consensus, which is a coin flip.',
   'Indiana\'s season is a warning about trusting the name. The Hoosiers went 3–9 ATS as their offense faded from +0.19 to +0.11 adjusted EPA per play while Josh Hoover, both top running backs and two linemen were hurt; the defense stayed 7th. Hoover threw for 115 yards in the title game. A limited practice report flips this to BYU.',
   'Watch, not used: BYU\'s rating has risen 1.8 points since Nov 21 while Indiana\'s slipped 0.4. Trend tested well before this season but did nothing in 2026, so it is shown only. Campus hosts are 6–2 straight up, 5–3 ATS in 12-team first rounds.'],
  'change': ['Hoover listed limited or out → enter it under news; it flips the side to BYU.',
             'A move in the consensus does not change the side: the model only disagrees with the market by the altitude, rest and special-teams nudges.',
             'Price shopping, not part of the pick: a book a full point better than the consensus on either side is worth checking (3 is the most common final margin).']},
 'Tennessee': {
  'side': 'Tennessee',
  'head': 'Tennessee by a hair against the consensus: a coin flip.',
  'paras': [
   'Two top-10 defenses (Tennessee 5th, Iowa 8th in adjusted EPA allowed) and two weak offenses (70th and 41st). The 37.5 total is the round\'s lowest, and low totals pile final margins onto 3 and 7, so the half-point around 7 matters more here than anywhere on the board.',
   'Tennessee QB Faizon Brandon is out for the playoff after knee surgery; George MacIntyre, who had been sharing snaps, starts. The injury happened Nov 28, before lines opened Dec 6, so −6.5 already prices it.',
   'Model inputs: special teams favor Tennessee (3rd vs 11th, +0.2); rest adds +0.1. The model sits about 0.3 points more bullish on Tennessee than the consensus, a coin flip. This season the board picked against Tennessee three times on nudges this small and lost all three.',
   'Tennessee covered 7 of 12 as its defense improved all year (adjusted EPA allowed fell from −0.02 to −0.23). It is tempting to read that as "the market underrates defense," but across 5,042 games offense and defense edges were priced equally. The ratings line (Tennessee by 2.8) leans Iowa and carries zero weight. Watch, not used: Iowa\'s rating has risen slightly faster since Nov 21 (+1.9 vs +0.8).'],
  'change': ['More Tennessee injury news (12 players already lost for the season) or Iowa news → enter under news.',
             'A move in the consensus does not change the side; only new information does.',
             'Price shopping, not part of the pick: in this low-total game 7 is the number that matters, so Tennessee −5.5 or Iowa +7 at a book is worth checking.']},
 'Texas': {
  'side': 'Texas',
  'head': 'Texas by a hair against the consensus: a coin flip.',
  'paras': [
   'Biggest spread of the round, −20.5 to −21.5 depending on the book. Texas\'s offense has been its weak side (77th in adjusted EPA per play; Arch Manning faced 11 first-half pressures in the SEC title game), but its defense is 6th. Boise State\'s defense is 107th.',
   'Special teams favor Texas (7th vs 43rd, +0.3) and rest adds +0.1. The model sits about 0.4 points more bullish on Texas than the consensus, a coin flip. The hook matters for anyone betting: in games lined 19–23, favorites won by exactly 21 about 5.7% of the time.',
   'Big college favorites of 21–35 covered only 48.1% since 2015, but that edge has faded to about 50% in recent seasons, so the board doesn\'t use it. The ratings line (Texas by 17) leans Boise and carries zero weight.',
   'Watch, not used: Texas\'s rating is up 0.8 since Nov 21; Boise\'s is down 3.2. Texas is coming off a 34–17 SEC title loss; teams off a loss covered 45.3% in bowl and playoff games (t = −1.6, not significant).'],
  'change': ['Price shopping, not part of the pick: 21 is a key number, so Texas −20.5 vs −21.5 is worth checking across books.',
             'Texas offensive-line or Manning injury news → enter under news.',
             'Boise State opt-outs or coaching news (Spencer Danielson is a carousel name) → enter under news.']},
 'Miami': {
  'side': 'Texas Tech',
  'head': 'Texas Tech by a hair against the consensus: a coin flip.',
  'paras': [
   'Shootout profile, with the total in the 60s. Miami has the No. 1 offense in adjusted EPA per play but the 44th defense, and its pass defense has been the soft spot. Texas Tech\'s defense is 9th and its offense 48th, led by dual-threat Tommy Castellanos. Miami just lost contain repeatedly against Wake Forest\'s mobile QB in the ACC title game.',
   'The board\'s biggest special-teams gap: Tech ranks 4th, Miami 67th, worth about +0.45 to Tech. Rest gives Miami +0.1. Net: the model sits about 0.3 points more bullish on Tech than the consensus, a coin flip.',
   'For anyone betting, the number matters: 7 is the second most common final margin in college football (7.9% of games), so Tech +7 is worth far more than +6.5.',
   'Watch, not used: Miami\'s rating has fallen 3.1 points since Nov 21 and Tech\'s has risen 3.1, the biggest trend gap of the round. The ratings line (Miami by 7.4) carries zero weight. Both teams lost their conference title games last week (Tech 34–33 to Utah on Dec 4, Miami 34–31 to Wake Forest on Dec 5), so the off-a-loss angle cancels.'],
  'change': ['Castellanos or Miami secondary injury news → enter under news.',
             'A move in the consensus does not change the side; only new information does.',
             'Price shopping, not part of the pick: Tech +7 or Miami −6 at a book is worth checking.']},
}
for g in D['games']:
    g['write'] = W[g['home']]
D['news'] = [
 {'team': 'Tennessee', 'text': 'QB Faizon Brandon out for the playoff (knee surgery, injured Nov 28); George MacIntyre starts. In the line since open.', 'src': 'CBS Sports, Dec 1'},
 {'team': 'Indiana', 'text': 'QB Josh Hoover working back from a shoulder injury; 115 passing yards in the Big Ten title game.', 'src': 'Yahoo Sports, Dec 7'},
 {'team': 'Iowa', 'text': 'DB Xavier Styles and RB LJ Phillips expected back.', 'src': 'Dec 7 reports'},
 {'team': 'Texas', 'text': 'Arch Manning faced 11 first-half pressures and 3 sacks in the SEC title loss; offensive line the concern.', 'src': 'SI, Dec 6'},
 {'team': 'All', 'text': 'No confirmed opt-outs for any first-round team as of Dec 7.', 'src': 'SportsBettingDime opt-out tracker'}]
D['sources'] = [
 ['NCAA.com: 2026-27 CFP schedule', 'https://www.ncaa.com/news/football/article/2026-12-06/2026-27-college-football-playoff-schedule-dates-tv-channel-sites'],
 ['Opening odds roundup (Daily Wire / Hard Rock Bet)', 'https://www.dailywire.com/news/12-team-college-football-playoff-field-is-set-fast-reaction-first-look-at-matchups-odds'],
 ['BYU opens as slight underdog (Yahoo Sports)', 'https://sports.yahoo.com/college-football/articles/byu-opens-slight-underdog-indiana-205428117.html'],
 ['Tennessee QB Faizon Brandon out (CBS Sports)', 'https://www.cbssports.com/college-football/news/tennessee-faizon-brandon-out-for-season-injury-cfp/'],
 ['Bowl opt-out tracker (SportsBettingDime)', 'https://www.sportsbettingdime.com/news/college-football/2026-bowl-opt-out-tracker-players-injuries/'],
 ['Bye teams 1–7 in quarterfinals (Eleven Warriors)', 'https://www.elevenwarriors.com/college-football/2025-26-college-football-playoff/2026/01/160863/teams-with-first-round-byes-are-1-7-in-quarterfinals-in-first-two-years-of-12-team-cfp'],
 ['How opt-outs drive bowl lines (ESPN)', 'https://www.espn.com/chalk/story/_/id/32868941/everchanging-bowl-game-odds-kenny-pickett-high-stakes-guessing-game-bookmakers-bettors'],
 ['Building CFB power ratings (Covers, Brad Powers)', 'https://www.covers.com/ncaaf/how-to-build-college-football-power-ratings-tips-from-brad-powers-4-3-2026'],
 ['Data: cfbfastR / sportsdataverse play-by-play, schedules and lines', 'https://github.com/sportsdataverse/cfbfastR-data']]
# ---- college-specific angles: weights, team home sites, game venues ----
import pandas as pd
A = json.load(open('/home/claude/model/angles.json'))
D['weights'].update({'alt': round(A['x_alt']['w'] / 2, 3), 'body': A['x_body']['w'], 'cold': A['x_cold_warm']['w']})
D['backtest']['angles'] = [{'key': k, **{f: v[f] for f in ('label', 'w', 't', 'n', 'raw', 'oos_n', 'oos_hit')}} for k, v in A.items()]
for x in D['backtest']['angles']:
    if x['key'] == 'x_alt': x['w'] = round(x['w'] / 2, 3); x['label'] += ' (half weight: 2021–25 alone went 131–121)'
TR = json.load(open('/home/claude/model/trend2026.json'))
for t, v in D['teams'].items(): v['trend'] = TR[t]
D['backtest']['signals'] += [
 {'signal': 'x_trend', 'label': 'Rating trend over the last ~4 weeks (improving vs fading)', 'n': 151, 't': 0.52, 'hit_all': 52.7, 'top_hit': 56.0, 'n_top': 50, 'eras': {'2015-18': None, '2019-22': None, '2023-25': None}, 'reg_t': 2.42, 'verdict': 'watch (failed the 2026 check, t = −0.1)', 'fdr': False},
 {'signal': 'x_def_minus_off', 'label': 'Edge built on defence rather than offence', 'n': 418, 't': -0.38, 'hit_all': 50.8, 'top_hit': 50.7, 'n_top': 139, 'eras': {'2015-18': None, '2019-22': None, '2023-25': None}, 'reg_t': 0.81, 'verdict': 'no edge', 'fdr': False}]
import os
if os.path.exists('/home/claude/model/bt2026_summary.json'): D['backtest']['replay'] = json.load(open('/home/claude/model/bt2026_summary.json'))
TI = pd.read_parquet('/home/claude/data/team_info_2026.parquet')
for c in ('latitude', 'longitude', 'elevation'): TI[c] = pd.to_numeric(TI[c], errors='coerce')
TI = TI.set_index('school')
for t, v in D['teams'].items():
    r = TI.loc[t]; v.update({'elev': round(float(r.elevation)), 'lat': round(float(r.latitude), 3), 'tz': r.timezone, 'warm': bool(r.latitude < 33.5)})
WXKEY = {'BYU': '331215', 'Tennessee': '331087', 'Texas': '351193', 'Miami': '2243453'}  # AccuWeather location keys (Provo, Knoxville, Austin, Miami Gardens)
for g in D['games']:
    r = TI.loc[g['home']]; g['site'] = {'elev': round(float(r.elevation)), 'lat': round(float(r.latitude), 3), 'lon': round(float(r.longitude), 3), 'tz': r.timezone, 'dome': bool(r.dome) if pd.notna(r.dome) else False, 'wx_key': WXKEY.get(g['home'])}
SITES = {'Fiesta Bowl': (330, 33.528, 'America/Phoenix', True, -112.263), 'Cotton Bowl': (180, 32.748, 'America/Chicago', True, -97.093), 'Peach Bowl': (300, 33.755, 'America/New_York', True, -84.401),
         'Rose Bowl': (250, 34.161, 'America/Los_Angeles', False, -118.168), 'Orange Bowl': (3, 25.958, 'America/New_York', False, -80.239), 'Sugar Bowl': (2, 29.951, 'America/Chicago', True, -90.081),
         'National Championship': (620, 36.091, 'America/Los_Angeles', True, -115.184)}
for b in D['bracket']:
    e, la, tz, dm, lo = SITES[b['bowl']]; b['site'] = {'elev': e, 'lat': la, 'lon': lo, 'tz': tz, 'dome': dm, 'wx_key': {'Rose Bowl': '337195', 'Orange Bowl': '2243453'}.get(b['bowl'])}
KO = {'Fiesta Bowl': '2026-12-31T00:30:00Z', 'Cotton Bowl': '2027-01-01T17:00:00Z', 'Peach Bowl': '2027-01-01T21:00:00Z', 'Rose Bowl': '2027-01-02T01:00:00Z',
      'Orange Bowl': '2027-01-15T00:30:00Z', 'Sugar Bowl': '2027-01-16T00:30:00Z', 'National Championship': '2027-01-26T00:30:00Z'}
for b in D['bracket']: b['kickoff'] = KO[b['bowl']]
json.dump(D, open('/home/claude/board/cfp.json', 'w'), separators=(',', ':'))
print('ok')
