// End-to-end QA of the CFP board in jsdom: rendering, feed parsing, pick consistency, outliers, in-game guard,
// synthetic semifinals, settings, bet log and CLV.
const {JSDOM}=require('jsdom');const fs=require('fs');
const html=fs.readFileSync('/home/claude/board/index.html','utf8');const data=fs.readFileSync('/home/claude/board/cfp.json','utf8');
let fails=0;const ok=(c,m)=>{console.log((c?'PASS ':'FAIL ')+m);if(!c)fails++};
const bk=(key,title,hs,tot=59.5,hp=-110,ap=-110,home='Utah Utes',away='Miami Hurricanes')=>({key,title,last_update:'2026-12-20T17:00:00Z',markets:[{key:'spreads',outcomes:[{name:home,price:hp,point:hs},{name:away,price:ap,point:-hs}]},{key:'totals',outcomes:[{name:'Over',price:-110,point:tot},{name:'Under',price:-110,point:tot}]}]});
const ev=(id,home,away,ko,books)=>({id,sport_key:'americanfootball_ncaaf',commence_time:ko,home_team:home,away_team:away,bookmakers:books});
const KO='2026-12-31T00:30:00Z';
function boot(now='2026-12-20T18:30:00Z'){return new Promise(res=>{const errs=[];
 const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,url:'https://dp9291-sys.github.io/nfl-board/cfp/',beforeParse(w){
  w.fetch=async u=>{if(u==='cfp.json')return{json:async()=>JSON.parse(data)};throw new TypeError('no net')};w.CSS={escape:s=>s};
  w.addEventListener('error',e=>errs.push(String(e.message)));w.Date.now=()=>Date.parse(now)}});
 dom.window.console.log=(...a)=>{if(String(a[0]).includes('Error'))errs.push(a.join(' '))};
 setTimeout(()=>res({w:dom.window,errs}),400)})}
const T=s=>s.textContent.replace(/\s+/g,' ').trim();
const paste=(w,feed)=>{const t=w.document.querySelector('#opaste');t.value=JSON.stringify(feed);t.dispatchEvent(new w.Event('change'))};
const row=(w,i=0)=>T(w.document.querySelectorAll('details.g summary')[i]);
const openG=(w,i=0)=>new Promise(r=>{const d=w.document.querySelectorAll('details.g')[i];if(!d.open){d.open=true;d.dispatchEvent(new w.Event('toggle'))}setTimeout(()=>r(d),60)});
const set=async(w,id,v)=>{const e=w.document.querySelector('#'+id);e.value=v;e.dispatchEvent(new w.Event('input'));e.dispatchEvent(new w.Event('change'));await new Promise(r=>setTimeout(r,60))};
(async()=>{
 // S0 load, every panel renders
 let {w,errs}=await boot();
 ok(w.document.querySelectorAll('details.g').length===4,'S0 four quarterfinal games render');
 for(let i=0;i<4;i++){const d=await openG(w,i);ok(!!d.querySelector('.panel .verdict')&&!!d.querySelector('.why .head'),`S0 panel ${i} renders verdict and written case`)}
 ok(T(w.document.querySelector('#rt')).includes('Georgia')&&T(w.document.querySelector('#brk')).includes('Orange Bowl')&&T(w.document.querySelector('#brk')).includes('Sugar Bowl'),'S0 ratings table and semifinal lookahead render');
 ok(T(w.document.querySelector('#replay')).includes('467'),'S0 season replay table renders');
 const rc=T(w.document.querySelector('#recap'));console.log('   S0 recap:',rc.slice(0,160));ok(!w.document.querySelector('#recapS').hidden&&/2–2/.test(rc)&&/Iowa 25, Tennessee 24/.test(rc),'S0 first-round recap renders 2–2');
 ok(/Dec 20/.test(T(w.document.querySelector('#ostat'))),'S0 fallback note names the Dec 20 lines');
 // S1 split market (Pinnacle Utah −2, two books Utah +1.5): default grades at the consensus
 paste(w,[ev('e1','Utah Utes','Miami Hurricanes',KO,[bk('pinnacle','Pinnacle',-2),bk('draftkings','DraftKings',-1.5),bk('fanduel','FanDuel',1.5),bk('betmgm','BetMGM',1.5),bk('williamhill_us','Caesars',0)])]);
 await new Promise(r=>setTimeout(r,80));let r0=row(w);console.log('   S1 row:',r0);
 ok(/Utah PKconsensus/.test(r0),'S1 market column shows the consensus (pick\'em)');
 ok(/Miami PK −110consensus · covers/.test(r0),'S1 pick graded at the consensus line (Miami PK)');
 let d=await openG(w,0);let v=T(d.querySelector('.panel'));
 ok(v.includes('Against the consensus line')&&v.includes('Price shopping, not part of the pick'),'S1 verdict is against the consensus, best price shown as a shopping note');
 const btn=T(d.querySelector('[data-log]'));ok(btn.includes('Miami PK'),'S1 log button matches pick ('+btn+')');
 ok(T(d.querySelector('td.best')).includes('PK'),'S1 books table highlights the consensus row');
 // S1b best-book grading still available
 await set(w,'priceAt','best');
 r0=row(w);console.log('   S1b row:',r0);ok(/Miami \+2 −110Pinnacle · market Utah PK/.test(r0),'S1b "Best available book" grades at the best price and names the market');
 await set(w,'priceAt','cons');
 // S2 one stale book
 paste(w,[ev('e1','Utah Utes','Miami Hurricanes',KO,[bk('pinnacle','Pinnacle',2),bk('draftkings','DraftKings',2),bk('fanduel','FanDuel',2),bk('betmgm','BetMGM',2.5),bk('stale','StaleBook',-1.5)])]);
 await new Promise(r=>setTimeout(r,80));r0=row(w);console.log('   S2 row:',r0);
 ok(!/StaleBook/.test(r0)&&/Miami −2consensus/.test(r0),'S2 consensus ignores the stale book');
 d=await openG(w,0);v=T(d.querySelector('.panel'));ok(v.includes('StaleBook')&&v.includes('Left out'),'S2 verdict names the excluded stale book');
 await set(w,'priceAt','best');await set(w,'outl','1');
 r0=row(w);ok(/StaleBook/.test(r0),'S2 "Include" setting prices the stale book');
 await set(w,'outl','0');await set(w,'priceAt','cons');
 // S3 feed lists the game the other way round
 paste(w,[ev('e1','Miami Hurricanes','Utah Utes',KO,[bk('fanduel','FanDuel',-1.5,59.5,-110,-110,'Miami Hurricanes','Utah Utes'),bk('pinnacle','Pinnacle',-2,59,-110,-110,'Miami Hurricanes','Utah Utes')])]);
 await new Promise(r=>setTimeout(r,80));r0=row(w);console.log('   S3 row:',r0);ok(/Miami −1\.5consensus/.test(r0),'S3 reversed home/away in feed reads Miami −1.5 consensus (median of −1.5 and −2)');
 // S4 Pinnacle far from everyone
 paste(w,[ev('e1','Utah Utes','Miami Hurricanes',KO,[bk('pinnacle','Pinnacle',-2),bk('draftkings','DraftKings',1.5),bk('fanduel','FanDuel',1.5),bk('betmgm','BetMGM',1.5)])]);
 await new Promise(r=>setTimeout(r,80));r0=row(w);console.log('   S4 row:',r0);ok(/Miami −1\.5consensus/.test(r0),'S4 anchor falls back to consensus when Pinnacle is 3.5 off');
 await set(w,'anchor','pin');
 d=await openG(w,0);ok(T(d.querySelector('.panel')).includes('Pinnacle is 3.5 points from every other book')&&/Miami −1\.5consensus/.test(row(w)),'S4 with Pinnacle anchor selected, far-off Pinnacle falls back to consensus and is flagged');
 await set(w,'anchor','cons');
 // S5 in-game guard
 ({w,errs}=await boot('2026-12-31T02:00:00Z'));
 paste(w,[ev('e1','Utah Utes','Miami Hurricanes',KO,[bk('fanduel','FanDuel',-10)])]);await new Promise(r=>setTimeout(r,80));
 ok(!/Utah −10/.test(row(w))&&/Dec 20/.test(row(w)),'S5 in-game odds ignored after kickoff');
 // S6 synthetic semifinal from the feed
 ({w,errs}=await boot());
 paste(w,[ev('s1','Georgia Bulldogs','Texas Longhorns','2027-01-15T00:30:00Z',[bk('fanduel','FanDuel',-6.5,48.5,-110,-110,'Georgia Bulldogs','Texas Longhorns')])]);await new Promise(r=>setTimeout(r,80));
 const rows=[...w.document.querySelectorAll('details.g summary')].map(T);const q=rows.find(x=>x.includes('Semifinal'));console.log('   S6 row:',q);
 ok(!!q&&/Georgia −6\.5/.test(q),'S6 semifinal appears from the feed with its line');
 d=await openG(w,rows.indexOf(q));v=T(d.querySelector('.panel'));ok(/Rest: 13 vs 13 days/.test(v)&&/none apply/.test(v),'S6 semifinal rest (13 vs 13, from the quarterfinal kickoffs) and angles computed');
 // S7 settings change the projection
 const before=row(w,0);await set(w,'restOn','0');
 ok(row(w,0)!==before&&/COIN FLIP/.test(row(w,0)),'S7 turning rest off turns Miami–Utah into a coin flip');await set(w,'restOn','1');
 // S8 bet log and CLV
 d=await openG(w,0);d.querySelector('[data-log]').click();await new Promise(r=>setTimeout(r,60));
 const tr=w.document.querySelector('#log tbody tr');ok(!!tr,'S8 bet logged');
 const line=T(tr.querySelector('td:nth-child(2) b'));const L=+line.split(' ').pop().replace('−','-').replace('PK','0');
 const ci=tr.querySelector('[data-bf="close"]');ci.value=String(L-1);ci.dispatchEvent(new w.Event('change',{bubbles:true}));await new Promise(r=>setTimeout(r,60));
 const tr2=w.document.querySelector('#log tbody tr');const rs=tr2.querySelector('[data-bf="res"]');rs.value='W';rs.dispatchEvent(new w.Event('change',{bubbles:true}));await new Promise(r=>setTimeout(r,60));
 const k=T(w.document.querySelector('#logk'));console.log('   S8 kpis:',k,'| bet:',line);ok(/1–0/.test(k)&&/\+1\.00avg CLV/.test(k)&&/100%beat the close/.test(k),'S8 record, CLV +1.00 and beat-the-close compute');
 ok(errs.length===0,'No script errors ('+errs.join('; ')+')');
 console.log(fails?`\n${fails} FAILED`:'\nALL PASSED');process.exit(0)})();
