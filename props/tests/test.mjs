// jsdom checks for the NFL Props Board: artifact mode (plain data, paste flow) and Pages mode (PIN unlock, one-tap refresh, history pull).
import { JSDOM } from 'jsdom';
import 'fake-indexeddb/auto';
import fs from 'fs';
import { webcrypto } from 'crypto';
import path from 'path';
import { fileURLToPath } from 'url';
const HERE = path.dirname(fileURLToPath(import.meta.url));
const html = fs.readFileSync(process.argv[2] || path.join(HERE, '..', 'board', 'index.html'), 'utf8');
const F = (f) => fs.readFileSync(path.join(HERE, f), 'utf8');
const NOW = Date.parse('2026-12-20T15:30:00Z');
let fails = 0; const ok = (c, m) => { console.log((c ? 'PASS ' : 'FAIL ') + m); if (!c) fails++; };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
// game count comes from the fixture (built from the latest board/data.json), not a fixed number
const NG = JSON.parse(fs.readFileSync(path.join(HERE, 'data_plain.json'), 'utf8')).games.length;
const IX = JSON.parse(fs.readFileSync(path.join(HERE, 'inj_expect.json'), 'utf8'));

let FAIL_EV = null, CLOCK = NOW, LINE_BUMP = 0, HIST_BUMP = 2;   // LINE_BUMP moves every rushing-yards line in later pulls; HIST_BUMP is the fetched closing line's move   // test switches: one event the API no longer has; the page's clock (moved past a kickoff)

function makeDom(url, dataFile, fetchLog) {
  return new JSDOM(html, {
    url, runScripts: 'dangerously', pretendToBeVisual: true,
    beforeParse(w) {
      Object.defineProperty(w, 'crypto', { value: webcrypto, configurable: true });
      w.indexedDB = indexedDB; w.TextEncoder = TextEncoder; w.TextDecoder = TextDecoder;
      w.URL.createObjectURL = () => 'blob:x';
      const RealDate = w.Date; w.Date.now = () => CLOCK;
      w.HTMLAnchorElement.prototype.click = function () { w.__downloads = (w.__downloads || 0) + 1; };
      w.fetch = async (u) => {
        u = String(u); fetchLog.push(u);
        const H = { get: (k) => ({ 'x-requests-remaining': '41234', 'x-requests-last': u.includes('/historical/') ? (u.includes('/events?') ? '1' : '50') : u.includes('/events?') ? '0' : '11' })[k] ?? null };
        const res = (txt, status = 200) => ({ ok: status < 400, status, headers: H, text: async () => txt, json: async () => JSON.parse(txt) });
        if (u.endsWith('data.json')) return res(F(dataFile));
        if (u.endsWith('history_plan.json')) return res(F('history_plan.json'));
        if (u.includes('site.api.espn.com') && u.includes('/injuries')) return res(F('espn_inj.json'));
        const bump = (ev, by) => { const e = JSON.parse(JSON.stringify(ev)); for (const b of e.bookmakers) for (const m of b.markets) if (m.key === 'player_rush_yds') for (const o of m.outcomes) o.point += by; return e; };
        const hm = u.match(/historical\/sports\/americanfootball_nfl\/events\/(ev\d+)\/odds/);
        if (hm) { const o = JSON.parse(F('odds.json'))[hm[1]]; const when = new URL(u).searchParams.get('date');
          return o ? res(JSON.stringify({ timestamp: when, data: bump(o, HIST_BUMP) })) : res(JSON.stringify({ message: 'not found' }), 422); }
        if (u.includes('/historical/') && u.includes('/events?')) return res(JSON.stringify({ timestamp: '2025-09-04T23:30:00Z', data: [{ id: 'h1', home_team: 'Philadelphia Eagles', away_team: 'Dallas Cowboys', commence_time: '2025-09-05T00:20:00Z' }, { id: 'h2', home_team: 'Los Angeles Chargers', away_team: 'Kansas City Chiefs', commence_time: '2025-09-06T00:00:00Z' }] }));
        if (u.includes('/historical/') && u.includes('/odds?')) return res(JSON.stringify({ timestamp: '2025-09-04T23:30:00Z', data: { id: 'h1', bookmakers: [{ key: 'draftkings', markets: [{ key: 'player_reception_yds', outcomes: [{ name: 'Over', description: 'CeeDee Lamb', point: 70.5, price: -115 }] }] }] } }));
        if (u.includes('/sports/americanfootball_nfl/odds?') && u.includes('markets=spreads')) return res(F('gamelines.json'));
        if (u.includes('/events?')) return res(F('events.json'));
        const m = u.match(/events\/(ev\d+)\/odds/);
        if (m && m[1] === FAIL_EV) return res(JSON.stringify({ message: 'Event not found. The event may have expired or the event id is invalid.' }), 404);
        if (m) { const o = JSON.parse(F('odds.json'))[m[1]]; return o ? res(JSON.stringify(LINE_BUMP ? bump(o, LINE_BUMP) : o)) : res(JSON.stringify({ id: m[1], bookmakers: [] })); }
        return res('{"message":"not found"}', 404);
      };
    },
  });
}

/* ---------- 1. artifact mode ---------- */
{
  const log = []; const dom = makeDom('https://claude.ai/artifact/x', 'data_plain.json', log); const w = dom.window, d = w.document; const $ = (s) => d.querySelector(s);
  const errs = []; w.addEventListener('error', (e) => errs.push(e.message + ' @' + (e.error && e.error.stack || '').split('\n').slice(0,3).join(' | ')));
  await wait(400);
  ok(/player props/.test($('#title').textContent), 'title: ' + $('#title').textContent.slice(0, 70));
  ok(d.querySelectorAll('#board details.g').length === NG, `board lists ${NG} games`);
  ok(/Pressure test/.test($('#edgeStress').textContent) && /clearly above zero/.test($('#edgeInfo').textContent), 'edge section shows the stress-test note');
  ok($('#lockScr').style.display === 'none', 'no PIN screen for plain data');
  {
    const q = JSON.parse(F('data_plain.json')).qa;
    ok(!q || (/Checked .*: (all checks passed|passed with \d+ warning|checks FAILED)/.test($('#qaLine').textContent) && (!q.rows.length || d.querySelectorAll('#qaBody tbody tr').length === q.rows.length)),
       'QA report card shown: ' + ($('#qaLine').textContent || '(no qa in data)').slice(0, 90));
  }
  // live injuries (ESPN fixture): key player Out in his team's first game only; teammates switch to the scenario; QB out holds the team
  {
    const I = w.__inj(); const G = (id) => I.find((g) => g.id === id);
    ok(/ESPN/.test($('#istat').textContent) && /status change/.test($('#istat').textContent), 'injury refresh at load: ' + $('#istat').textContent.slice(0, 120));
    ok(IX.out_id && !G(IX.gid).ids.includes(IX.out_id), `${IX.out_name} (Out) removed from ${IX.gid}`);
    ok(G(IX.gid).mk[IX.mate_id]?.[IX.market]?.md === IX.md, `teammate switched to the "${IX.out_name} out" projection (${IX.market} median ${IX.md})`);
    const later = IX.later && JSON.parse(F('data_plain.json')).games.find((g) => g.id === IX.later);
    if (later) ok(!later.players.some((p) => p.id === IX.out_id) || G(IX.later).ids.includes(IX.out_id), `${IX.out_name} still projected for his next game (${IX.later}): a designation covers one game`);
    else console.log('SKIP one-game designation check: no team has two games on this board');
    ok(IX.qb_team && G(IX.qb_gid).hold.length > 0 && G(IX.qb_gid).inj.qbOut.includes(IX.qb_team), `${IX.qb_team} starting QB out: team held back`);
  }
  // refresh is blocked inside Claude -> fallback opens
  w.fetch = async () => { throw new TypeError('blocked'); };
  $('#okey').value = 'TESTKEY'; $('#okey').dispatchEvent(new w.Event('input'));
  $('#oRefresh').click(); await wait(100);
  ok(/blocks outside requests/.test($('#ostat').textContent) && $('#ofallback').open, 'refresh fails gracefully in Claude and opens the paste steps');
  // paste event list, then a game's props
  const ta = $('#opaste'); ta.value = F('events.json'); ta.dispatchEvent(new w.Event('change')); await wait(50);
  ok(new RegExp(`Found ${NG} game IDs`).test($('#ostat').textContent), 'event list paste: ' + $('#ostat').textContent);
  ok(d.querySelectorAll('#gameFeeds a').length >= 12, 'per-game props links appear');
  ta.value = JSON.stringify(JSON.parse(F('odds.json')).ev0); ta.dispatchEvent(new w.Event('change')); await wait(50);
  ok(/Loaded props for 1 game/.test($('#ostat').textContent), 'props paste loads');
  const rows = d.querySelectorAll('#best tbody tr').length; ok(rows > 0, `best bets table has ${rows} rows`);
  ok(/fanduel/i.test($('#best').textContent) && /Rushing yards/.test($('#best').textContent) && /Under/.test($('#best').textContent), 'best bets are rushing-yards unders at FanDuel (tested rule)');
  ok(![...d.querySelectorAll('#best tbody tr')].some((tr) => /Receiving yards|Passing yards/.test(tr.textContent) && /Over/.test(tr.textContent)), 'over +150 (EV above the 10% cap) is not a bet');
  ok(/Tested rules/.test($('#tierTxt').textContent) && $('#edgeT').querySelectorAll('tbody tr').length === 6, 'tested rules and closing-line results shown');
  ok(!/betmgm/i.test($('#best').textContent), 'BetMGM excluded by default');
  // open a game panel
  const g0 = d.querySelector('#board details.g'); g0.open = true; g0.dispatchEvent(new w.Event('toggle')); await wait(20);
  ok(g0.querySelectorAll('.panel tbody tr').length > 10, 'game panel lists player markets');
  // log best bet and check CLV from snapshot
  d.querySelector('[data-logbest="0"]').click(); await wait(20);
  ok(d.querySelectorAll('#log tbody tr').length === 1, 'bet logged');
  ok(/%/.test(d.querySelector('#log tbody tr td:nth-child(6)').textContent), 'line value computed from saved snapshot: ' + d.querySelector('#log tbody tr td:nth-child(6)').textContent);
  // calculator
  const first = JSON.parse(F('data_plain.json')).games[0].players.find((p) => p.mk.rec_yds);
  $('#cP').value = `${first.name} (${first.team})`; $('#cP').dispatchEvent(new w.Event('change'));
  $('#cM').value = 'rec_yds'; $('#cM').dispatchEvent(new w.Event('change'));
  $('#cO').value = '-110'; $('#cU').value = '-110'; $('#cO').dispatchEvent(new w.Event('input'));
  ok(/Over .*%/.test($('#cRes').textContent) && /EV/.test($('#cRes').textContent), 'calculator: ' + $('#cRes').textContent.slice(0, 120));
  // trust slider moves EV
  const ev1 = [...d.querySelectorAll('#best tbody tr')].map((tr) => tr.textContent).join('|');
  $('#trust').value = '2'; $('#trust').dispatchEvent(new w.Event('input'));
  const ev2 = [...d.querySelectorAll('#best tbody tr')].map((tr) => tr.textContent).join('|'); ok(ev1 !== ev2, 'model-influence slider changes the priced bets');
  // filters
  $('#fMk').value = 'receptions'; $('#fMk').dispatchEvent(new w.Event('input'));
  ok(d.querySelectorAll('#best tbody tr').length === 0, 'market filter applies to best bets');
  $('#fMk').value = ''; $('#fMk').dispatchEvent(new w.Event('input'));
  // CSV + backup
  $('#csvExport').click(); await wait(30); ok((w.__downloads || 0) >= 1, 'CSV download offered');
  ok(/GitHub Pages/.test($('#hEst').textContent), 'history pull explains it needs the Pages copy');
  ok(errs.length === 0, 'no uncaught errors: ' + errs.join('; '));
  w.close();
}

/* ---------- 2. Pages mode ---------- */
{
  const log = []; const dom = makeDom('https://dp9291-sys.github.io/nfl-board/props/', 'data_enc.json', log); const w = dom.window, d = w.document; const $ = (s) => d.querySelector(s);
  const errs = []; w.addEventListener('error', (e) => errs.push(e.message + ' @' + (e.error && e.error.stack || '').split('\n').slice(0,3).join(' | ')));
  await wait(300);
  ok($('#lockScr').style.display === '', 'PIN screen shown for encrypted data');
  $('#lockPin').value = '1111'; $('#lockForm').dispatchEvent(new w.Event('submit', { cancelable: true })); await wait(800);
  ok(/Wrong PIN/.test($('#lockMsg').textContent), 'wrong PIN rejected');
  $('#lockPin').value = '2468'; $('#lockForm').dispatchEvent(new w.Event('submit', { cancelable: true })); await wait(1200);
  ok($('#lockScr').style.display === 'none' && /player props/.test($('#title').textContent), 'right PIN unlocks the board');
  ok(!!w.localStorage.getItem('nflats_lockkey'), 'PIN remembered (shared with the ATS board)');
  $('#okey').value = 'TESTKEY'; $('#okey').dispatchEvent(new w.Event('input'));
  ok(w.localStorage.getItem('nflats_okey') === '"TESTKEY"', 'key saved under the same browser key as the ATS board');
  $('#oRefresh').click(); await wait(5000);
  ok(new RegExp(`Props loaded for ${NG} games`).test($('#ostat').textContent), 'one-tap refresh: ' + $('#ostat').textContent);
  ok(log.filter((u) => /events\/ev\d+\/odds/.test(u)).length === NG && log.some((u) => /regions=us/.test(u) && /player_kicking_points/.test(u)), 'calls each game with all 11 markets');
  ok(d.querySelectorAll('#best tbody tr').length > 0, 'best bets after refresh');
  ok(!(w.__BEST || []).some((x) => x.g.id === IX.qb_gid && x.p.team === IX.qb_team) && !(w.__BEST || []).some((x) => x.p.id === IX.out_id && x.g.id === IX.gid), 'no best bets for a held-back team or a player ruled out');
  {
    const B = w.__BEST || [], bank = 1000, sum = (f) => B.reduce((m, x) => { const k = f(x); m[k] = (m[k] || 0) + x.stake; return m; }, {});
    const sl = (x) => new Date(x.g.kickoff).toLocaleDateString('en-CA', { timeZone: 'America/New_York' });
    const mx = (o) => Math.max(0, ...Object.values(o));
    ok(B.length > 0 && mx(sum(sl)) <= 0.05 * bank + 1 && mx(sum((x) => x.g.id)) <= 0.02 * bank + 1 && mx(sum((x) => x.p.team)) <= 0.02 * bank + 1 && B.every((x) => x.stake <= 15.01),
       `exposure caps hold: max slate $${mx(sum(sl)).toFixed(0)}, game $${mx(sum((x) => x.g.id)).toFixed(0)}, team $${mx(sum((x) => x.p.team)).toFixed(0)} on a $1,000 bankroll`);
    ok(((w.__HELD || []).length === 0) || /more held back by the caps/.test($('#bbNote').textContent), `bets squeezed out by the caps are reported (${(w.__HELD || []).length} held)`);
    $('#capS').value = '50'; $('#capG').value = '50'; $('#capT').value = '50'; $('#capS').dispatchEvent(new w.Event('input')); await wait(50);
    ok((w.__BEST || []).length >= B.length && !(w.__HELD || []).length, 'raising the caps releases the held bets');
    $('#capS').value = '5'; $('#capG').value = '2'; $('#capT').value = '2'; $('#capS').dispatchEvent(new w.Event('input')); await wait(50);
  }
  {
    const lg = w.__inj().find((g) => g.id === IX.line_gid);
    ok(/Game line moved since the build for/.test($('#ostat').textContent) && lg.hold.length > 0 && !(w.__BEST || []).some((x) => x.g.id === IX.line_gid),
       `game whose total moved 3 points is flagged and its bets held back (${IX.line_gid})`);
    ok(w.__inj().filter((g) => g.id !== IX.line_gid && g.id !== IX.qb_gid).every((g) => g.hold.length === 0), 'games whose line did not move are untouched');
  }
  ok(/41,234/.test($('#kpis').textContent), 'credits left shown');
  // model track record: every tier A/B pick is recorded at its first line, closing lines come from a pull near kickoff or
  // the history endpoint after kickoff, and picks are graded at both prices from the results in the data
  {
    const TR = () => w.__trk().picks, key = (x) => [x.g.id, x.p.id, x.mk, x.side].join('|');
    const pre = (w.__BEST || []).concat(w.__HELD || []);
    ok(pre.length > 0 && pre.every((x) => TR()[key(x)] && TR()[key(x)].open.line === x.line && TR()[key(x)].open.am === x.am),
       `every tier A/B pick on the board is tracked, cap-held ones too (${Object.keys(TR()).length} tracked, ${(w.__HELD || []).length} held by caps)`);
    ok(Object.values(TR()).every((t) => (t.tier === 'a' || t.tier === 'b') && t.curve && t.curve.v.length === 41), 'only tier A/B picks are tracked, each with its line curve');
    // anytime TD section: the best estimate is the books' chance with the vig removed when lines are loaded, else the
    // model's; the model's chance sits beside it with the reasons, and 12+ point disagreements are flagged
    {
      const rows = [...d.querySelectorAll('#tdTab tbody tr')], DD = JSON.parse(F('data_plain.json')), num = (c) => parseFloat(c.textContent);
      const best = rows.map((r) => num(r.cells[1]));
      ok(rows.length > 0 && best.every((v, i) => i === 0 || v <= best[i - 1] + 1e-9), `TD section sorted by best estimate (${rows.length} shown, top ${best[0]}%)`);
      const exp = Math.round(1000 * (100 / 280) / 1.1) / 10, br = rows.filter((r) => /books/.test(r.cells[1].textContent)), mr = rows.filter((r) => /model/.test(r.cells[1].textContent));
      ok(br.length > 0 && br.every((r) => Math.abs(num(r.cells[1]) - exp) < 0.11 && Math.abs(num(r.cells[3]) - exp) < 0.11),
         `with lines loaded the best estimate is the books' chance, vig removed (+180 at 3 books -> ${exp}%, ${br.length} players)`);
      ok(mr.length > 0 && mr.every((r) => num(r.cells[1]) === num(r.cells[2]) && r.cells[3].textContent.trim() === '—'), `without a price the best estimate is the model's chance (${mr.length} players)`);
      const tdp = Object.fromEntries(DD.games.flatMap((g) => g.players.filter((p) => p.td).map((p) => [[p.name, p.team, g.away + ' @ ' + g.home].join('|'), p.td])));
      const key = (r) => [r.cells[0].querySelector('b').textContent].concat(r.cells[0].querySelector('small').textContent.split(' · ').slice(1, 3)).join('|');
      ok(rows.every((r) => Math.abs(num(r.cells[2]) - Math.round(1000 * tdp[key(r)].p) / 10) < 0.11), 'model column is the calibrated chance from the data');
      const gap = (r) => num(r.cells[3]) - num(r.cells[2]), flagged = br.filter((r) => /MUCH HIGHER/.test(r.textContent));
      ok(flagged.length > 0 && br.every((r) => Math.abs(gap(r)) < 11.9 ? !/MUCH HIGHER/.test(r.textContent) : Math.abs(gap(r)) > 12.1 ? new RegExp(gap(r) > 0 ? 'BOOKS MUCH HIGHER' : 'MODEL MUCH HIGHER').test(r.textContent) : true) && mr.every((r) => !/MUCH HIGHER/.test(r.textContent)),
         `disagreements of 12+ points flagged with the right side (${flagged.length})`);
      ok(rows.every((r) => { const t = tdp[key(r)], x = r.cells[4].textContent; return (!t.ss || !t.ss[0] || x.includes(`scored in ${t.ss[1]} of ${t.ss[0]} games this season`)) && (t.xtd == null || x.includes(`${(+t.xtd).toFixed(2)} expected TDs a game`)) && (t.itt == null || x.includes(`projected ${(+t.itt).toFixed(1)} points`)); }),
         'reasons show the season scoring record, expected TDs from his touches and team points');
      ok(!/TD WATCH/.test(d.body.textContent) && !d.querySelector('#tdShow'), 'TD watch is gone');
      ok(DD.games.every((g) => g.players.every((p) => !p.td || Math.abs(p.mk.anytime_td.s[1] / 1e4 - p.td.p) < 2e-4)), 'board TD distribution carries the calibrated chance');
    }
    const rd = JSON.parse(F('data_plain.json')), RG = rd.results.g, RC = rd.results.cols, KO = Object.fromEntries(rd.games.map((g) => [g.id, Date.parse(g.kickoff)]));
    const gids = [...new Set(Object.values(TR()).map((t) => t.gid))].sort((a, b) => KO[a] - KO[b]);
    const G1 = gids[0], G2 = gids.find((g) => KO[g] > KO[G1]);
    const open0 = Object.fromEntries(Object.values(TR()).map((t) => [t.k, t.open.line]));
    // a later pull, 30 minutes before the first tracked game, with every rushing line 1 yard higher
    CLOCK = KO[G1] - 30 * 60e3; LINE_BUMP = 1; $('#oRefresh').click(); await wait(5000);
    const g1p = Object.values(TR()).filter((t) => t.gid === G1);
    ok(Object.values(TR()).every((t) => t.open.line === open0[t.k] || !(t.k in open0)), 'flagged line stays as first seen after the lines move');
    ok(g1p.length > 0 && g1p.every((t) => t.lq && t.lq.ts === CLOCK && t.lq.q.some((q) => q[1] === t.open.line + (t.mk === 'rush_yds' ? 1 : 0))), `last quote before kickoff saved from the pull (${g1p.length} picks in ${G1})`);
    // after kickoff: game 1 closes from that pull (30 min before); game 2's last pull was hours earlier, so its close is fetched
    LINE_BUMP = 0; CLOCK = Math.max(KO[G1], KO[G2]) + 15 * 60e3; const nH = log.length;
    await w.__trkRun(); await wait(300);
    const g2p = Object.values(TR()).filter((t) => t.gid === G2), hist = log.slice(nH).filter((u) => /historical\/.*events\/ev\d+\/odds/.test(u));
    ok(g1p.every((t) => TR()[t.k].close && TR()[t.k].close.src === 'pull' && TR()[t.k].close.line === t.open.line + (t.mk === 'rush_yds' ? 1 : 0) && isFinite(TR()[t.k].close.clv)), 'closing line from your pull within 45 minutes of kickoff');
    ok(g2p.length > 0 && g2p.every((t) => TR()[t.k].close && TR()[t.k].close.src === 'history' && TR()[t.k].close.line === t.open.line + (t.mk === 'rush_yds' ? HIST_BUMP : 0)), `closing line fetched after kickoff when the last pull was too early (${g2p.length} picks in ${G2})`);
    ok(hist.length >= 1 && !hist.some((u) => u.includes('/' + w.__trk().picks[g1p[0].k].evid + '/')) && hist.every((u) => /markets=(player_rush_yds|player_anytime_td)(,(player_rush_yds|player_anytime_td))?(&|$)/.test(u) && /date=/.test(u)),
       `history fetched once per game that needs it, only the tracked markets (${hist.length} request${hist.length > 1 ? 's' : ''})`);
    ok(g1p.concat(g2p).every((t) => { const c = TR()[t.k].close; return c.clv < 0 === (c.fair * (1 + (t.open.am > 0 ? t.open.am / 100 : 100 / -t.open.am)) - 1 < 0); }), 'line value sign matches the closing fair chance');
    // grading: at the flagged line and at the closing line, from the data's results; a player missing from the box score is void
    const exp = (t, L) => { const row = RG[t.gid][t.pid], a = row ? row[RC.indexOf(t.mk)] : null; return a == null ? 'V' : a === L ? 'P' : (t.side === 'under' ? a < L : a > L) ? 'W' : 'L'; };
    const done = Object.values(TR()).filter((t) => KO[t.gid] <= CLOCK);
    ok(done.every((t) => !t.lq && !t.curve) && Object.values(TR()).filter((t) => KO[t.gid] > CLOCK).every((t) => t.curve), 'graded picks drop their saved quotes and curve; open ones keep them');
    ok(done.length > 0 && done.every((t) => t.res && t.res.o === exp(t, t.open.line) && t.res.c === exp(t, t.close.line)), `${done.length} started picks graded at both prices (${done.filter((t) => t.res.o === 'W').length} won at the flagged line)`);
    ok(Object.values(TR()).filter((t) => KO[t.gid] > CLOCK).every((t) => !t.res), 'games not yet played are not graded');
    const tiered = done.filter((t) => t.tier !== 'td'), W = tiered.filter((t) => t.res.o === 'W').length, L = tiered.filter((t) => t.res.o === 'L').length;
    const allRow = [...d.querySelectorAll('#trkSum tbody tr')].find((r) => /All tiers/.test(r.cells[0].textContent));
    ok(allRow && allRow.cells[2].textContent.startsWith(`${W}–${L}`), 'summary record matches the graded picks: ' + (allRow ? allRow.textContent.replace(/\s+/g, ' ').slice(0, 120) : 'no table'));
    ok(/beat the close/.test($('#trkK').textContent) && d.querySelectorAll('#trkList tbody tr').length === Object.keys(TR()).length, 'track record KPIs and every pick listed');
    const tr0 = JSON.stringify(w.__trk().picks); await w.__trkRun(); ok(JSON.stringify(w.__trk().picks) === tr0 && log.slice(nH).filter((u) => /historical\/.*events\/ev\d+\/odds/.test(u)).length === hist.length, 'running again changes nothing and spends no more credits');
    // every player's chances saved before kickoff are graded from the box scores and summed by band
    {
      const C = w.__trk().tdc || {}, gd = Object.entries(C).filter(([, g]) => g.y), ci = RC.indexOf('anytime_td');
      const n = gd.reduce((s, [, g]) => s + Object.values(g.y).filter((v) => v != null).length, 0);
      const tn = [...d.querySelectorAll('#tdRec tbody tr')].reduce((s, r) => s + (+r.cells[1].textContent), 0);
      ok(gd.length >= 2 && gd.every(([gid]) => KO[gid] <= CLOCK) && Object.entries(C).filter(([gid]) => KO[gid] > CLOCK).every(([, g]) => !g.y), `TD chances graded only for games that started (${gd.length})`);
      ok(gd.every(([gid, g]) => Object.entries(g.y).every(([pid, y]) => { const row = RG[gid][pid]; return row == null ? y === null : y === (row[ci] > 0 ? 1 : 0); })), 'graded from the box score; players missing from it are left out');
      ok(gd.some(([, g]) => Object.values(g.p).some((v) => Math.abs(v[0] - (100 / 280) / 1.1) < 1e-3)) && gd.every(([, g]) => Object.values(g.p).every((v) => v[1] > 0)), "books' and model's chances saved before kickoff");
      ok(n > 0 && tn === n && /graded this season/.test($('#tdRecNote').textContent), `chance record counts every graded player (${n})`);
    }
    CLOCK = NOW;
  }
  // the clock moves past the first kickoff and the last game's event is gone: started games and the dead event are skipped,
  // every other game still loads and the board refreshes
  {
    const EVS = JSON.parse(F('events.json')); const t0 = Math.min(...EVS.map((e) => Date.parse(e.commence_time)));
    const begun = EVS.filter((e) => Date.parse(e.commence_time) <= t0 + 60e3).map((e) => e.id);
    FAIL_EV = EVS.filter((e) => !begun.includes(e.id)).slice(-1)[0].id; CLOCK = t0 + 60e3; const nS = log.length;
    $('#oRefresh').click(); await wait(5000);
    const st = $('#ostat').textContent;
    ok(new RegExp(`Props loaded for ${NG - begun.length - 1} games?`).test(st) && /Skipped 1:/.test(st) && /event no longer listed/.test(st) && new RegExp(`${begun.length} games? already under way`).test(st),
       `dead event and ${begun.length} started game(s) skipped, rest loaded: ` + st.slice(0, 200));
    ok(!log.slice(nS).some((u) => begun.some((id) => u.includes(`events/${id}/odds`))), 'no credits spent on started games');
    ok(d.querySelectorAll('#best tbody tr').length > 0 && !$('#oRefresh').disabled, 'board refreshed and button re-enabled after the skips');
    FAIL_EV = null; CLOCK = NOW;
  }
  // per-game refresh with core markets
  $('#mkSet').value = 'core'; const n0 = log.length;
  const g1 = d.querySelector('#board details.g'); g1.open = true; g1.dispatchEvent(new w.Event('toggle')); await wait(20);
  g1.querySelector('[data-rg]').click(); await wait(500);
  const calls = log.slice(n0).filter((u) => /\/events\/[^/]+\/odds\?/.test(u)); ok(calls.length === 1 && !/kicking/.test(calls[0]), 'single-game refresh uses core markets only');
  ok(log.slice(n0).filter((u) => /markets=spreads,totals/.test(u)).length === 1, 'single-game refresh also checks the game line (one request)');
  // history pull
  await wait(200);
  ok(/still to pull/.test($('#hEst').textContent), 'history estimate: ' + $('#hEst').textContent);
  $('#hFrom').value = '2024'; $('#hFrom').dispatchEvent(new w.Event('change')); await wait(100);
  $('#hStart').click(); await wait(2500);
  ok(/Done/.test($('#hStat').textContent) || /Pulled 3 of 3/.test($('#hStat').textContent), 'history pull: ' + $('#hStat').textContent);
  $('#hDl').click(); await wait(300); ok((w.__downloads || 0) >= 1, 'history file download offered');
  ok(errs.length === 0, 'no uncaught errors: ' + errs.join('; '));
  w.close();
}
console.log(fails ? `${fails} FAILED` : 'ALL PASSED'); process.exit(fails ? 1 : 0);
