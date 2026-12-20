// End-to-end QA of the CFP board in jsdom: rendering, feed parsing, pick consistency, outliers, in-game guard,
// synthetic quarterfinals, settings, bet log and CLV.
const {JSDOM}=require('jsdom');const fs=require('fs');
const html=fs.readFileSync('/home/claude/board/index.html','utf8');const data=fs.readFileSync('/home/claude/board/cfp.json','utf8');
let fails=0;const ok=(c,m)=>{console.log((c?'PASS ':'FAIL ')+m);if(!c)fails++};
const bk=(key,title,hs,tot=42.5,hp=-110,ap=-110,home='BYU Cougars',away='Indiana Hoosiers')=>({key,title,last_update:'2026-12-07T17:00:00Z',markets:[{key:'spreads',outcomes:[{name:home,price:hp,point:hs},{name:away,price:ap,point:-hs}]},{key:'totals',outcomes:[{name:'Over',price:-110,point:tot},{name:'Under',price:-110,point:tot}]}]});
const ev=(id,home,away,ko,books)=>({id,sport_key:'americanfootball_ncaaf',commence_time:ko,home_team:home,away_team:away,bookmakers:books});
const KO='2026-12-19T01:00:00Z';
function boot(now='2026-12-07T17:30:00Z'){return new Promise(res=>{const errs=[];
 const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,url:'https://dp9291-sys.github.io/nfl-board/cfp/',beforeParse(w){
  w.fetch=async u=>{if(u==='cfp.json')return{json:async()=>JSON.parse(data)};throw new TypeError('no net')};w.CSS={escape:s=>s};
  w.addEventListener('error',e=>errs.push(String(e.message)));w.Date.now=()=>Date.parse(now)}});
 dom.window.console.log=(...a)=>{if(String(a[0]).includes('Error'))errs.push(a.join(' '))};
 setTimeout(()=>res({w:dom.window,errs}),400)})}
const T=s=>s.textContent.replace(/\s+/g,' ').trim();
const paste=(w,feed)=>{const t=w.document.querySelector('#opaste');t.value=JSON.stringify(feed);t.dispatchEvent(new w.Event('change'))};
const row=(w,i=0)=>T(w.document.querySelectorAll('details.g summary')[i]);
const openG=(w,i=0)=>new Promise(r=>{const d=w.document.querySelectorAll('details.g')[i];if(!d.open){d.open=true;d.dispatchEvent(new w.Event('toggle'))}setTimeout(()=>r(d),60)});
(async()=>{
 // S0 load, every panel renders
 let {w,errs}=await boot();
 ok(w.document.querySelectorAll('details.g').length===4,'S0 four first-round games render');
 for(let i=0;i<4;i++){const d=await openG(w,i);ok(!!d.querySelector('.panel .verdict'),`S0 panel ${i} renders verdict`)}
 ok(T(w.document.querySelector('#rt')).includes('Georgia')&&T(w.document.querySelector('#brk')).includes('Fiesta'),'S0 ratings table and bracket render');
 ok(T(w.document.querySelector('#replay')).includes('467'),'S0 season replay table renders');
 // S1 split market like today's (Pinnacle BYU -2, FanDuel BYU +1.5): default grades at the consensus
 paste(w,[ev('e1','BYU Cougars','Indiana Hoosiers',KO,[bk('pinnacle','Pinnacle',-2,42),bk('draftkings','DraftKings',-1.5),bk('fanduel','FanDuel',1.5),bk('betmgm','BetMGM',1.5),bk('williamhill_us','Caesars',0)])]);
 await new Promise(r=>setTimeout(r,80));let r0=row(w);console.log('   S1 row:',r0);
 ok(/BYU PKconsensus/.test(r0),'S1 market column shows the consensus (pick\'em)');
 ok(/Indiana PK −110consensus · covers/.test(r0)&&/COIN FLIP/.test(r0),'S1 pick graded at the consensus line (Indiana PK, coin flip)');
 let d=await openG(w,0);let v=T(d.querySelector('.panel'));
 ok(v.includes('Against the consensus line')&&v.includes('Price shopping, not part of the pick'),'S1 verdict is against the consensus, best price shown as a shopping note');
 const btn=T(d.querySelector('[data-log]'));ok(btn.includes('Indiana PK'),'S1 log button matches pick ('+btn+')');
 ok(T(d.querySelector('td.best')).includes('PK'),'S1 books table highlights the consensus row');
 // S1b best-book grading still available
 w.document.querySelector('#priceAt').value='best';w.document.querySelector('#priceAt').dispatchEvent(new w.Event('input'));await new Promise(r=>setTimeout(r,60));
 r0=row(w);console.log('   S1b row:',r0);ok(/ −110(Pinnacle|FanDuel|BetMGM|DraftKings) · market BYU PK/.test(r0),'S1b "Best available book" grades at the best price and names the market');
 w.document.querySelector('#priceAt').value='cons';w.document.querySelector('#priceAt').dispatchEvent(new w.Event('input'));
 // S2 one stale book
 paste(w,[ev('e1','BYU Cougars','Indiana Hoosiers',KO,[bk('pinnacle','Pinnacle',2),bk('draftkings','DraftKings',2),bk('fanduel','FanDuel',2),bk('betmgm','BetMGM',2.5),bk('stale','StaleBook',-1.5)])]);
 await new Promise(r=>setTimeout(r,80));r0=row(w);console.log('   S2 row:',r0);
 ok(!/StaleBook/.test(r0)&&/Indiana −2consensus/.test(r0),'S2 consensus ignores the stale book');
 d=await openG(w,0);v=T(d.querySelector('.panel'));ok(v.includes('StaleBook')&&v.includes('Left out'),'S2 verdict names the excluded stale book');
 w.document.querySelector('#priceAt').value='best';w.document.querySelector('#priceAt').dispatchEvent(new w.Event('input'));w.document.querySelector('#outl').value='1';w.document.querySelector('#outl').dispatchEvent(new w.Event('input'));await new Promise(r=>setTimeout(r,60));
 r0=row(w);ok(/StaleBook/.test(r0),'S2 "Include" setting prices the stale book ('+r0.slice(r0.indexOf('PK')>0?0:0,0)+')');
 w.document.querySelector('#outl').value='0';w.document.querySelector('#outl').dispatchEvent(new w.Event('input'));w.document.querySelector('#priceAt').value='cons';w.document.querySelector('#priceAt').dispatchEvent(new w.Event('input'));
 // S3 feed lists the game the other way round
 paste(w,[ev('e1','Indiana Hoosiers','BYU Cougars',KO,[bk('fanduel','FanDuel',-1.5,42.5,-110,-110,'Indiana Hoosiers','BYU Cougars'),bk('pinnacle','Pinnacle',-2,42,-110,-110,'Indiana Hoosiers','BYU Cougars')])]);
 await new Promise(r=>setTimeout(r,80));r0=row(w);console.log('   S3 row:',r0);ok(/Indiana −1\.5consensus/.test(r0),'S3 reversed home/away in feed reads Indiana −1.5 consensus (median of −1.5 and −2)');
 // S4 Pinnacle far from everyone
 paste(w,[ev('e1','BYU Cougars','Indiana Hoosiers',KO,[bk('pinnacle','Pinnacle',-2),bk('draftkings','DraftKings',1.5),bk('fanduel','FanDuel',1.5),bk('betmgm','BetMGM',1.5)])]);
 await new Promise(r=>setTimeout(r,80));r0=row(w);console.log('   S4 row:',r0);ok(/Indiana −1\.5consensus/.test(r0),'S4 anchor falls back to consensus when Pinnacle is 3.5 off');
 w.document.querySelector('#anchor').value='pin';w.document.querySelector('#anchor').dispatchEvent(new w.Event('input'));await new Promise(r=>setTimeout(r,60));
 d=await openG(w,0);ok(T(d.querySelector('.panel')).includes('Pinnacle is 3.5 points from every other book')&&/Indiana −1\.5consensus/.test(row(w)),'S4 with Pinnacle anchor selected, far-off Pinnacle falls back to consensus and is flagged');
 w.document.querySelector('#anchor').value='cons';w.document.querySelector('#anchor').dispatchEvent(new w.Event('input'));
 // S5 in-game guard
 ({w,errs}=await boot('2026-12-19T02:00:00Z'));
 paste(w,[ev('e1','BYU Cougars','Indiana Hoosiers',KO,[bk('fanduel','FanDuel',-10)])]);await new Promise(r=>setTimeout(r,80));
 ok(!/BYU −10/.test(row(w))&&/Dec 16/.test(row(w)),'S5 in-game odds ignored after kickoff');
 // S6 synthetic quarterfinal
 ({w,errs}=await boot());
 paste(w,[ev('q1','Georgia Bulldogs','Indiana Hoosiers','2027-01-01T21:00:00Z',[bk('fanduel','FanDuel',-7.5,45.5,-110,-110,'Georgia Bulldogs','Indiana Hoosiers')])]);await new Promise(r=>setTimeout(r,80));
 const rows=[...w.document.querySelectorAll('details.g summary')].map(T);const q=rows.find(x=>x.includes('Quarterfinal'));console.log('   S6 row:',q);
 ok(!!q&&/Georgia −7\.5/.test(q),'S6 quarterfinal appears from the feed with its line');
 d=await openG(w,rows.indexOf(q));v=T(d.querySelector('.panel'));ok(/Rest: 27 vs 14 days/.test(v)&&/none apply/.test(v),'S6 QF rest (27 vs 14) and dome angles computed');
 // S7 settings change the projection
 const projOf=()=>{const s=T(w.document.querySelectorAll('details.g summary')[0]);return s};
 const before=projOf();w.document.querySelector('#altOn').value='0';w.document.querySelector('#altOn').dispatchEvent(new w.Event('input'));await new Promise(r=>setTimeout(r,60));
 ok(projOf()!==before,'S7 turning college angles off changes BYU–Indiana');w.document.querySelector('#altOn').value='1';w.document.querySelector('#altOn').dispatchEvent(new w.Event('input'));
 // S8 bet log and CLV
 d=await openG(w,0);d.querySelector('[data-log]').click();await new Promise(r=>setTimeout(r,60));
 const tr=w.document.querySelector('#log tbody tr');ok(!!tr,'S8 bet logged');
 const line=T(tr.querySelector('td:nth-child(2) b'));const L=+line.split(' ').pop().replace('−','-').replace('PK','0');
 const ci=tr.querySelector('[data-bf="close"]');ci.value=String(L-1);ci.dispatchEvent(new w.Event('change',{bubbles:true}));await new Promise(r=>setTimeout(r,60));
 const tr2=w.document.querySelector('#log tbody tr');const rs=tr2.querySelector('[data-bf="res"]');rs.value='W';rs.dispatchEvent(new w.Event('change',{bubbles:true}));await new Promise(r=>setTimeout(r,60));
 const k=T(w.document.querySelector('#logk'));console.log('   S8 kpis:',k,'| bet:',line);ok(/1–0/.test(k)&&/\+1\.00avg CLV/.test(k)&&/100%beat the close/.test(k),'S8 record, CLV +1.00 and beat-the-close compute');
 ok(errs.length===0,'No script errors ('+errs.join('; ')+')');
 console.log(fails?`\n${fails} FAILED`:'\nALL PASSED');process.exit(0)})();
