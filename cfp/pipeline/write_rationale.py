"""Merge the written handicaps into cfp.json (the board's data file)."""
import json
D = json.load(open('/home/claude/model/cfp_base.json'))
for g in D['games']:
    g['fallback']['books'] = [b for b in g['fallback']['books'] if b['title'] != 'Yahoo-listed book']
W = {
 'Utah': {
  'side': 'Miami',
  'head': 'Miami −1.5: Tier B, and the whole edge is the rest gap.',
  'paras': [
   'The market makes Miami a 1.5-point favorite over unbeaten Utah (it opened around −2.5 to −3), with the total at 59.5. Most tickets are on Utah but the bigger money has leaned Miami. The ratings line has Utah by 1.2 on a neutral field and carries zero weight.',
   'Model inputs: Utah last played Dec 4 and will have had 26 days off; Miami played Dec 19 and gets 11. At the board\'s 0.13 points per day of extra rest, that is 2.0 points to Miami. Special teams give Utah 0.15 (42nd vs 82nd). The projection is Miami by 3.3: Miami covers 54.2% at −1.5, an expected value of +3.5% → Tier B. Turn the rest input off and this is a coin flip.',
   'How much to trust that: teams with 10 or more extra days of rest have covered only 7 of 26 bowl and playoff games since 2015, and 2 of 12 in 2024–25; bye teams are 2–6 ATS in 12-team quarterfinals. Those samples are small, the signal did not survive the false-discovery check, and books have watched the same two years. Making the lower seed the favorite here suggests the market already leans this way.',
   'Matchup: a shootout profile. Miami has the No. 1 offense in adjusted EPA per play but the 38th defense; Utah is 4th and 32nd. Miami needed double overtime and three comebacks to beat Texas Tech (Mensah 41 of 52 for 360 yards). Utah QB Devon Dampier is from the Phoenix area, and Utah chose the Fiesta over the Rose partly for the shorter layoff. Indoor game, no weather.'],
  'change': ['Miami injuries from the double-overtime game → enter under news.',
             'A move in the consensus does not change the side; the gap to the market is the rest and special-teams shade, about 1.8 points.',
             'Price shopping, not part of the pick: 3 is the most common final margin, so Miami −1.5 or −2 is worth far more than −3.']},
 'Notre Dame': {
  'side': 'Iowa',
  'head': 'Iowa +10.5: Tier A, built on rust and special teams.',
  'paras': [
   'Notre Dame opened −10.5 (−10 at some books) with the total up from 42.5 to 43.5, and nearly all tracked spread money is on the Irish. The ratings line makes it Notre Dame by 8.1, so even the ratings lean Iowa, but they carry zero weight.',
   'Model inputs: Notre Dame has not played since Nov 28. By kickoff that is 34 days, against Iowa\'s 13; the gap is capped at 21 days, worth 2.8 points to Iowa, the biggest rest shade on the board. Special teams add 0.45 to Iowa (11th nationally vs Notre Dame\'s 118th). The projection is Notre Dame by 7.3: Iowa covers 58.4% at +10.5, an expected value of +11.5% → Tier A.',
   'This is the most extreme version of the rest signal, so the caveat from the Fiesta case applies with full force: it is a small-sample effect that has been strongest in the last two playoffs. The special-teams half is the board\'s best-supported input. Turn rest off and Iowa +10.5 is a coin flip.',
   'Matchup: Notre Dame is the better team (rating +23.6 vs +17.1; offense 2nd, defense 4th), and its only loss was 28–24 at BYU. Iowa wins with defense (9th) and the kicking game, went 10–3 ATS, and just won at Tennessee as a 4-point underdog. With a total in the low 40s, margins of 7 and 10 come up often, and +10.5 sits on the right side of both. Indoor game.'],
  'change': ['Notre Dame opt-outs or portal departures before Jan 1 → enter under news.',
             'Iowa injuries from the Tennessee game → enter under news.',
             'Price shopping, not part of the pick: +10.5 or better keeps 10 on your side; +9.5 gives it back.']},
 'Georgia': {
  'side': 'BYU',
  'head': 'BYU +17.5: a lean, not a bet.',
  'paras': [
   'Georgia opened −16.5 and is −17.5, with the total up from 47.5 to 49.5. Most spread tickets and money are on BYU, yet the line moved toward Georgia. Atlanta is close to a home game for the Bulldogs; the model treats every quarterfinal as neutral and leaves crowd effects to the market.',
   'Model inputs: Georgia rests 27 days to BYU\'s 14, worth 1.7 points to BYU; special teams give Georgia 0.25 (2nd vs 30th). The projection is Georgia by 16.0: BYU covers 53.8% at +17.5, an expected value of +2.8%, just short of Tier B. The ratings line agrees almost exactly (Georgia by 16.0).',
   'Georgia is the best team in the field by every measure here: rating +28.5, top defense, 2nd-best special teams, 11–2 ATS. It has also lost in the quarterfinals in each of the last two seasons, and bye teams are 1–7 straight up in 12-team quarterfinals. BYU has beaten Notre Dame and Indiana; Bear Bachmeier accounted for three touchdowns against the Hoosiers.',
   'Indoor game. No major new injuries reported for either team as of Dec 20.'],
  'change': ['Georgia opt-outs or injuries → enter under news.',
             'BYU injuries from the Indiana game → enter under news.',
             'This stays a lean unless news adds about half a point toward BYU.']},
 'Wake Forest': {
  'side': 'Texas',
  'head': 'Texas −3.5: Tier B, with rust on top of a coaching change the market already sees.',
  'paras': [
   'The lower seed is favored: Texas opened −2.5 and is −3.5, total 48.5 → 51.5. Wake Forest\'s head coach, Jake Dickert, took the Michigan job and the school will not let him coach in the playoff. Assistant head coach Justin Kramer is expected to lead the team; the offensive and defensive coordinators are staying for the run, though most of the staff is expected to follow Dickert afterward. The market has priced that; nothing on this board adds to it.',
   'Model inputs: Wake rests 27 days to Texas\'s 13, worth 1.9 points to Texas; special teams add 0.3 to Texas (4th vs 38th). The projection is Texas by 5.7: Texas covers 55.0% at −3.5, an expected value of +4.9%, a hair under Tier A. Turn rest off and it is a coin flip.',
   'Don\'t add a coordinator adjustment for Wake: both coordinators are staying, and the head-coach change is already in the line. The ratings line (a pick\'em) doesn\'t see the coaching change at all. Wake is excellent on both sides by adjusted EPA (offense 3rd, defense 2nd); Texas is 66th on offense but 6th on defense, and Arch Manning threw three touchdowns against Boise State.',
   'Weather: the Rose Bowl is the only outdoor quarterfinal. Use Refresh weather closer to kickoff; wind of 10 mph or more would trim the total used for key numbers.'],
  'change': ['More Wake Forest staff leaving before Jan 1 → enter under news.',
             'Texas injuries from the Boise State game → enter under news.',
             'Price shopping, not part of the pick: Texas −3 at any book is worth much more than −3.5 (3 is the most common margin).']},
}
for g in D['games']:
    g['write'] = W.get(g['home'])
D['lines_asof'] = 'Dec 20'
LOOK = {'round': 'Semifinal', 'title': 'Semifinal lookahead',
        'intro': 'Possible semifinal matchups, shown as this model\'s ratings line on a neutral field, shaded for rest and college angles. The Fiesta Bowl winner gets two extra days before the Sugar Bowl. Market lines will differ; these are for orientation only.'}
RECAP = {'title': 'First round: how the board did',
         'intro': 'All four first-round picks were coin flips (no bets), graded at the consensus line published Dec 16. The board went 2–2.',
         'note': 'Vs close is how many points the published number beat (+) or trailed (−) the closing line reported by FOX Sports. Texas Tech\'s +2 came from Castellanos winning his court fight after the refresh, not from the model.'}
D['news'] = [
 {'team': 'Wake Forest', 'text': 'HC Jake Dickert left for Michigan and will not coach in the playoff. Assistant head coach Justin Kramer expected to lead; OC Rob Ezell and DC Scottie Hazelton staying through the run.', 'src': 'theScore / FOX Sports / Heavy, Dec 11–14'},
 {'team': 'Texas', 'text': 'Beat Boise State 44–18: Manning three TD passes to Ryan Wingo, Derrek Cooper 143 rushing yards. RB Hollywood Smothers still out (knee).', 'src': 'AP via CFP, Dec 19'},
 {'team': 'Miami', 'text': 'Beat Texas Tech 35–33 in double overtime after erasing three deficits. OC Shannon Dawson (FAU head-coach hire) still calling plays.', 'src': 'ESPN / AP, Dec 20'},
 {'team': 'Utah', 'text': '13–0; last played Dec 4. Chose the Fiesta Bowl over the Rose Bowl, in part for the shorter layoff. QB Devon Dampier is from the Phoenix area.', 'src': 'Deseret News, Dec 6'},
 {'team': 'Iowa', 'text': 'Won 25–24 at Tennessee as a 4-point underdog on Hank Brown\'s fumble-recovery touchdown with 2:35 left.', 'src': 'AP via CFP, Dec 19'},
 {'team': 'Notre Dame', 'text': 'Has not played since Nov 28. Only loss 28–24 at BYU.', 'src': 'FOX Sports, Dec 20'},
 {'team': 'BYU', 'text': 'Beat Indiana 31–21: Bachmeier three touchdowns, a 100-yard interception return.', 'src': 'BYU Athletics / Yahoo Sports, Dec 18'},
 {'team': 'Georgia', 'text': 'Plays in Atlanta; lost in the quarterfinals in each of the last two seasons.', 'src': 'CBS Sports, Dec 20'},
 {'team': 'All', 'text': 'No quarterfinal opt-outs found in reports through Dec 20. Availability reports will be checked at the Dec 29 refresh.', 'src': 'Dec 20 search'}]
D['sources'] = [
 ['First-round results and closing lines (FOX Sports)', 'https://www.foxsports.com/stories/college-football/2026-27-cfp-first-round-odds-lines-spreads-what-know-all-4-games'],
 ['Quarterfinal opening odds (CBS Sports)', 'https://www.cbssports.com/college-football/news/college-football-playoff-odds-2026-quarterfinals-bowl-games/'],
 ['Quarterfinal line moves and betting splits (Cleatz)', 'https://cleatz.com/college-football-playoff-quarterfinal-odds/'],
 ['Dickert won\'t coach Wake Forest in the Rose Bowl (theScore)', 'https://thescore.com/ncaaf/news/3681296'],
 ['Wake Forest staff through the playoff (Spectrum News)', 'https://spectrumnews1.com/ky/louisville/news/2026/12/14/wake-forest-ad-says-most-of-dickert-s-coaching-staff-likely-following-him-to-michigan-after-cfp-run'],
 ['Miami 35, Texas Tech 33 (CFP recap)', 'https://collegefootballplayoff.com/sports/2026/12/20/R1-ttu-at-mia'],
 ['Iowa 25, Tennessee 24 (CFP recap)', 'https://collegefootballplayoff.com/sports/2026/12/19/R1-iowa-at-tenn'],
 ['Why Utah chose the Fiesta Bowl (Deseret News)', 'https://www.deseret.com/sports/2026/12/06/why-utah-utes-chose-fiesta-bowl'],
 ['Bye teams 1–7 in quarterfinals (Eleven Warriors)', 'https://www.elevenwarriors.com/college-football/2025-26-college-football-playoff/2026/01/160863/teams-with-first-round-byes-are-1-7-in-quarterfinals-in-first-two-years-of-12-team-cfp'],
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
SITES = {'Fiesta Bowl': (330, 33.528, 'America/Phoenix', True, -112.263), 'Cotton Bowl': (180, 32.748, 'America/Chicago', True, -97.093), 'Peach Bowl': (300, 33.755, 'America/New_York', True, -84.401),
         'Rose Bowl': (250, 34.161, 'America/Los_Angeles', False, -118.168), 'Orange Bowl': (3, 25.958, 'America/New_York', False, -80.239), 'Sugar Bowl': (2, 29.951, 'America/Chicago', True, -90.081),
         'National Championship': (620, 36.091, 'America/Los_Angeles', True, -115.184)}
BWX = {'Rose Bowl': '337195', 'Orange Bowl': '2243453'}  # AccuWeather keys for outdoor bowl sites (Pasadena, Miami Gardens)
for g in D['games']:
    if g.get('neutral') and g.get('bowl') in SITES:
        e, la, tz, dm, lo = SITES[g['bowl']]; g['site'] = {'elev': e, 'lat': la, 'lon': lo, 'tz': tz, 'dome': dm, 'wx_key': BWX.get(g['bowl']), 'name': g['venue']}
    else:
        r = TI.loc[g['home']]; g['site'] = {'elev': round(float(r.elevation)), 'lat': round(float(r.latitude), 3), 'lon': round(float(r.longitude), 3), 'tz': r.timezone, 'dome': bool(r.dome) if pd.notna(r.dome) else False, 'wx_key': WXKEY.get(g['home'])}
for b in D['bracket']:
    e, la, tz, dm, lo = SITES[b['bowl']]; b['site'] = {'elev': e, 'lat': la, 'lon': lo, 'tz': tz, 'dome': dm, 'wx_key': BWX.get(b['bowl']), 'name': b['site']}
KO = {'Fiesta Bowl': '2026-12-31T00:30:00Z', 'Cotton Bowl': '2027-01-01T17:00:00Z', 'Peach Bowl': '2027-01-01T21:00:00Z', 'Rose Bowl': '2027-01-02T01:00:00Z',
      'Orange Bowl': '2027-01-15T00:30:00Z', 'Sugar Bowl': '2027-01-16T00:30:00Z', 'National Championship': '2027-01-26T00:30:00Z'}
for b in D['bracket']: b['kickoff'] = KO[b['bowl']]
D['lookahead'] = LOOK
D['recap_meta'] = RECAP
json.dump(D, open('/home/claude/board/cfp.json', 'w'), separators=(',', ':'))
print('ok')
