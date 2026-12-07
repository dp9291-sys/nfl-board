const {JSDOM}=require('jsdom');const fs=require('fs');
const html=fs.readFileSync('../board/index.html','utf8');const data=fs.readFileSync('../board/cfp.json','utf8');
const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,url:'https://example.org/',beforeParse(w){w.fetch=async u=>({json:async()=>JSON.parse(data)});w.CSS={escape:s=>s};}});
const w=dom.window;w.console.log=(...a)=>console.log('[page]',...a);
setTimeout(()=>{const $=s=>w.document.querySelector(s);
 console.log('TITLE:',$('#title').textContent);
 for(const s of w.document.querySelectorAll('details.g summary'))console.log(s.textContent.replace(/\s+/g,' ').trim());
 console.log('KPIS:',$('#kpis').textContent.replace(/\s+/g,' '));
 console.log('BRK:',$('#brk').textContent.replace(/\s+/g,' ').slice(0,600));
 // open first game panel
 const d=w.document.querySelector('details.g');d.open=true;d.dispatchEvent(new w.Event('toggle'));
 setTimeout(()=>{console.log('PANEL:',d.querySelector('.panel')?.textContent.replace(/\s+/g,' ').slice(0,1500));
 // synthetic feed
 const ev=(id,h,a,ko,books)=>({id,sport_key:'americanfootball_ncaaf',commence_time:ko,home_team:h,away_team:a,bookmakers:books});
 const bk=(key,title,h,a,hp,ap,tot)=>({key,title,last_update:'2026-12-08T15:00:00Z',markets:[{key:'spreads',outcomes:[{name:h[0],price:hp,point:h[1]},{name:a[0],price:ap,point:a[1]}]},{key:'totals',outcomes:[{name:'Over',price:-110,point:tot},{name:'Under',price:-110,point:tot}]}]});
 const feed=[ev('e1','BYU Cougars','Indiana Hoosiers','2026-12-19T01:00:00Z',[bk('fanduel','FanDuel',['BYU Cougars',1.5],['Indiana Hoosiers',-1.5],-110,-110,42.5),bk('draftkings','DraftKings',['BYU Cougars',2.5],['Indiana Hoosiers',-2.5],-115,-105,42.5),bk('pinnacle','Pinnacle',['BYU Cougars',2],['Indiana Hoosiers',-2],-105,-105,42)]),
  ev('e2','Tennessee Volunteers','Iowa Hawkeyes','2026-12-19T17:00:00Z',[bk('fanduel','FanDuel',['Tennessee Volunteers',-6.5],['Iowa Hawkeyes',6.5],-110,-110,37.5),bk('betmgm','BetMGM',['Tennessee Volunteers',-5.5],['Iowa Hawkeyes',5.5],-110,-110,37.5)]),
  ev('e3','Georgia Bulldogs','Indiana Hoosiers','2027-01-01T21:00:00Z',[bk('fanduel','FanDuel',['Georgia Bulldogs',-7.5],['Indiana Hoosiers',7.5],-110,-110,45.5)]),
  ev('e4','Miami (OH) RedHawks','Ohio Bobcats','2026-12-20T17:00:00Z',[])];
 const ta=$('#opaste');ta.value=JSON.stringify(feed);ta.dispatchEvent(new w.Event('change'));
 setTimeout(()=>{console.log('STAT:',$('#ostat').textContent);
  for(const s of w.document.querySelectorAll('details.g summary'))console.log(s.textContent.replace(/\s+/g,' ').trim());
  const ds=[...w.document.querySelectorAll('details.g')];const q=ds.find(x=>x.dataset.id.startsWith('ev_'));q.open=true;q.dispatchEvent(new w.Event('toggle'));
  setTimeout(()=>{console.log('QF PANEL:',q.querySelector('.panel').textContent.replace(/\s+/g,' ').slice(0,900));
   // chip test on BYU game
   const b=ds[0];b.open=true;b.dispatchEvent(new w.Event('toggle'));
   setTimeout(()=>{const chip=b.querySelector('[data-chip="aInj"][data-v="4.0"]');chip.click();
    setTimeout(()=>{console.log('AFTER IND QB OUT:',w.document.querySelector('details.g summary').textContent.replace(/\s+/g,' ').trim());
     console.log('TIERS:',$('#tiers').textContent.replace(/\s+/g,' '));console.log('CTX:',$('#ctx').textContent.replace(/\s+/g,' '));console.log('BT:',$('#btCall').textContent.replace(/\s+/g,' '));
     console.log('RT rows',w.document.querySelectorAll('#rt tbody tr').length);process.exit(0)},50)},50)},50)},100)},100)},500);
