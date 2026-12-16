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
   'The market has flipped. Indiana opened −2.5; BYU is now a 1.5- to 2-point home favorite (FanDuel −1.5, Fanatics −2), and the move came even though most reported money has been on Indiana. Books usually move against public money only for respected bettors. The ratings line still has Indiana by 1.2 on BYU\'s field but carries zero weight.',
   'Model inputs: altitude +0.8 to BYU (Provo sits about 1,180 m / 3,900 ft above Bloomington; half weight because 2021–25 alone went only 131–121), rest −0.9 (BYU idle 20 days, Indiana 13; the better-rested side covered 46.7% of bowl and playoff games), special teams −0.1. Net: the model makes it BYU by 1.3, about 0.2 points more bullish on Indiana than the consensus. Coin flip.',
   'Josh Hoover is back as the starter. Cignetti called him close to 100% on Nov 30, but he has played through a throwing-shoulder injury since mid-October and threw for 115 yards in the Big Ten title game. Indiana went 3–9 ATS this season while its offense faded. A limited practice report or a short leash for Hoover flips this to BYU.',
   'Weather: AccuWeather has Provo near 32°F at kickoff with a light east wind (about 5 mph), so there is no total shading. The cold-weather angle doesn\'t apply: neither team is a warm-climate school. The CFP has cleared the LaVell Edwards Stadium field after surface concerns. Watch, not used: BYU\'s rating is up 1.8 since Nov 21 and Indiana\'s is down 0.4.'],
  'change': ['Hoover listed limited or out → enter it under news; it flips the side to BYU.',
             'A further move in the consensus does not change the side: the model only disagrees with the market by the altitude, rest and special-teams nudges.',
             'Price shopping, not part of the pick: Indiana +2 at Fanatics is a half-point better than the consensus; 3 is still the number that matters most.']},
 'Tennessee': {
  'side': 'Tennessee',
  'head': 'Tennessee by a hair against the consensus: a coin flip.',
  'paras': [
   'Money has come in on Iowa: Tennessee opened −6 to −6.5 and is now −4.5 (−4 at a few books). The total of 36.5 is the lowest of the round. The ratings line (Tennessee by 2.8) leaned Iowa from the start, so the market has moved toward it, but ratings carry zero weight.',
   'Injuries: Tennessee QB Faizon Brandon is out (knee surgery, already in the opening line); George MacIntyre starts and says he is feeling his best since his own knee recovery. Safety Edrees Farooq and WR Mike Matthews are also out. Iowa RB Kamari Moulton is out after surgery but hasn\'t played since Week 8, so that is priced. Iowa has won five straight.',
   'Model inputs: special teams favor Tennessee (3rd vs 11th, +0.2) and rest adds +0.1. The model makes it Tennessee by 4.8, about 0.3 points more bullish on Tennessee than the consensus. Coin flip. With a total this low, final margins pile onto 3 and 7; at −4.5 both sit on the same side of the number, so the half-point to −4 is worth little.',
   'Weather: AccuWeather has Knoxville around 47°F and dry with a light wind at the noon kickoff. No shading. Watch, not used: Iowa\'s rating has risen slightly faster since Nov 21 (+1.9 vs +0.8).'],
  'change': ['More Tennessee secondary injuries or Iowa news → enter under news.',
             'A further move in the consensus does not change the side; only new information does.',
             'Price shopping, not part of the pick: if the line drifts toward 7, that number matters far more than 4 vs 4.5.']},
 'Texas': {
  'side': 'Texas',
  'head': 'Texas by a hair against the consensus: a coin flip.',
  'paras': [
   'The line has dropped 3 points: Texas opened −21 to −21.5 and is now −18.5 (−19 at some books), with the total at 51.5. That puts the market close to the ratings line (Texas by 17.1), which still carries zero weight.',
   'Texas injuries are long-standing and priced: RB Hollywood Smothers has been out since early November (knee), and DT Hero Kanu and S Kobe Black are out for the season. A photo of Arch Manning in a sling drew attention, but Orangebloods reported no reason for alarm. Boise State: CB Cam Jamerson and WR Kamryn Jones were reported as transfer-portal entries on Dec 13.',
   'Model inputs: special teams favor Texas (7th vs 43rd, +0.3) and rest adds +0.1. The model makes it Texas by 18.9, about 0.4 points more bullish on Texas than the consensus. Coin flip. Big college favorites of 21–35 covered only 48.1% since 2015, but that edge has faded to about 50% recently and the line is no longer in that band.',
   'Weather: AccuWeather has Austin near 67°F with a light wind. No shading. Watch, not used: Texas\'s rating is up 0.8 since Nov 21 while Boise\'s is down 3.2; Texas is coming off its SEC title loss (teams off a loss covered 45.3% in bowl and playoff games, not significant).'],
  'change': ['Manning\'s shoulder listed limited → enter under news.',
             'Confirmation that Boise\'s portal entrants won\'t play → enter under news (small: a starting CB is about 0.7).',
             'Price shopping, not part of the pick: between 17 and 21 the half-point is worth little; 17 is the nearer key number.']},
 'Miami': {
  'side': 'Texas Tech',
  'head': 'Texas Tech by a hair against the consensus: a coin flip.',
  'paras': [
   'The big news of the round: Texas Tech QB Tommy Castellanos was ruled ineligible on Dec 15 after a Kentucky appeals court dissolved the injunction that had let him play. Texas Tech says it will pursue every legal option before Saturday. If he can\'t play, Will Hammond starts; he went 6–1 as the starter earlier this season and plans to enter the transfer portal but is staying through the playoff. The line jumped from Miami −7 to −9.5 at DraftKings and the total fell from 64.5 to 61.5.',
   'Because the model is anchored to the consensus, the quarterback change is already in the line. Do not also enter "QB → backup" under news: that would count it twice. The ratings line (Miami by 7.4) was built with Castellanos playing and is stale, but it carries zero weight anyway.',
   'Model inputs: the board\'s biggest special-teams gap, Tech 4th vs Miami 67th, worth about +0.45 to Tech; rest gives Miami +0.1. The model makes it Miami by 9.2, about 0.3 points more bullish on Tech than the consensus. Coin flip.',
   'Two-way risk for anyone betting: if a court restores Castellanos before kickoff, the line likely snaps back toward 7 and Tech +9.5 would look cheap; if he is confirmed out, it could reach 10, which is a key number (4.2% of games). The model has no edge on the legal outcome. Also: Miami OC Shannon Dawson has taken the FAU head-coaching job but is expected to call plays through the playoff. Weather: AccuWeather has Miami Gardens mild with a north wind around 8 mph (gusts 14), below the 10 mph threshold for shading the total.'],
  'change': ['Castellanos restored to eligibility → the consensus moves back toward 7 and the board regrades on the next line refresh; enter nothing manually.',
             'Confirmed out → expect 10; Tech +10 is worth noticeably more than +9.5.',
             'Price shopping, not part of the pick: Tech +10 or Miami −9 at a book is worth checking.']},
}
for g in D['games']:
    g['write'] = W[g['home']]
D['lines_asof'] = 'Dec 16'
D['news'] = [
 {'team': 'Texas Tech', 'text': 'QB Tommy Castellanos ruled ineligible after a Kentucky appeals court dissolved his injunction (Dec 15). Texas Tech is pursuing legal options; Will Hammond is expected to start if he can\'t play. Line Miami −7 → −9.5, total 64.5 → 61.5.', 'src': 'ESPN / CBS Sports, Dec 15–16'},
 {'team': 'Miami', 'text': 'OC Shannon Dawson hired as FAU head coach; expected to stay through the playoff.', 'src': 'ESPN via theScore'},
 {'team': 'Indiana', 'text': 'QB Josh Hoover back as starter, called close to 100% (Nov 30); has played through a throwing-shoulder injury since mid-October.', 'src': 'Dec reports'},
 {'team': 'BYU', 'text': 'No reported injuries or opt-outs. Now a 1.5- to 2-point favorite after Indiana opened −2.5. CFP cleared the stadium field after surface concerns.', 'src': 'SI / Deseret News, Dec 14–16'},
 {'team': 'Tennessee', 'text': 'QB Faizon Brandon out (priced since open); MacIntyre starts. S Edrees Farooq and WR Mike Matthews out (knee).', 'src': 'CBS Sports / Dec reports'},
 {'team': 'Iowa', 'text': 'RB Kamari Moulton out after surgery (hasn\'t played since Week 8). Five-game win streak.', 'src': 'Dec reports'},
 {'team': 'Texas', 'text': 'RB Hollywood Smothers out since early November (knee); DT Hero Kanu and S Kobe Black out for the season. Manning sling photo: "no reason for alarm" per Orangebloods.', 'src': 'Bleacher Report, Dec 14'},
 {'team': 'Boise State', 'text': 'CB Cam Jamerson and WR Kamryn Jones reported as transfer-portal entries.', 'src': 'Dec 13 reports'},
 {'team': 'All', 'text': 'No CFP player opt-outs reported. AccuWeather: no first-round site forecast at 10 mph wind or more; Provo near freezing at night.', 'src': 'Opt-out trackers / AccuWeather, Dec 16'}]
D['sources'] = [
 ['Castellanos ruled ineligible (ESPN)', 'https://www.espn.com/college-football/story/_/id/50791213/court-ruling-puts-status-texas-tech-qb-castellanos-question'],
 ['Line moves after the ruling (CBS Sports)', 'https://www.cbssports.com/college-football/news/texas-tech-qb-thomas-castellanos-ineligible-cfp-miami/'],
 ['BYU now a slight favorite (SI / FanDuel odds)', 'https://si.com/betting/indiana-vs-byu-opening-odds-for-college-football-playoff-first-round-byu-set-as-slight-favorite'],
 ['Arch Manning sling update (Bleacher Report)', 'https://bleacherreport.com/articles/25543189-arch-manning-injury-update-after-texas-qb-uses-sling-photo-ahead-cfp-game-vs-boise-state'],
 ['Dawson to FAU, staying through CFP (theScore)', 'https://www.thescore.com/ncaaf/news/3680690/miami-oc-dawson-signs-deal-to-take-over-as-fa-us-coach'],
 ['NCAA.com: 2026-27 CFP schedule', 'https://www.ncaa.com/news/football/article/2026-12-06/2026-27-college-football-playoff-schedule-dates-tv-channel-sites'],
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
