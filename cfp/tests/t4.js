const {JSDOM}=require('jsdom');const fs=require('fs');
const html=fs.readFileSync('../board/index.html','utf8');const data=fs.readFileSync('../board/cfp.json','utf8');
const bk=(key,title,h,a,hp,ap,tot)=>({key,title,last_update:'2026-12-08T15:00:00Z',markets:[{key:'spreads',outcomes:[{name:h[0],price:hp,point:h[1]},{name:a[0],price:ap,point:a[1]}]},{key:'totals',outcomes:[{name:'Over',price:-110,point:tot},{name:'Under',price:-110,point:tot}]}]});
const feed=[{id:'e1',sport_key:'americanfootball_ncaaf',commence_time:'2026-12-19T01:00:00Z',home_team:'BYU Cougars',away_team:'Indiana Hoosiers',bookmakers:[bk('fanduel','FanDuel',['BYU Cougars',1.5],['Indiana Hoosiers',-1.5],-110,-110,42.5),bk('pinnacle','Pinnacle',['BYU Cougars',2],['Indiana Hoosiers',-2],-104,-106,42)]}];
function hourly(){const t=[],n=16*24;const base=Date.parse('2026-12-08T00:00:00Z');for(let i=0;i<n;i++)t.push(new Date(base+i*3600e3).toISOString().slice(0,16));const f=v=>t.map(()=>v);return{time:t,temperature_2m:f(31),apparent_temperature:f(22),wind_speed_10m:f(13),wind_gusts_10m:f(25),precipitation_probability:f(40),snowfall:f(0.2)}}
function run(host,blocked){return new Promise(res=>{const log=[];
 const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,url:`https://${host}/nfl-board/cfp/`,beforeParse(w){
  w.localStorage.setItem('nflats_okey',JSON.stringify('KEY123'));
  w.fetch=async(u,o)=>{log.push(String(u).slice(0,60));if(u==='cfp.json')return{json:async()=>JSON.parse(data)};if(blocked)throw new TypeError('Failed to fetch');
   if(String(u).includes('the-odds-api'))return{ok:true,status:200,text:async()=>JSON.stringify(feed),headers:{get:k=>k==='x-requests-remaining'?'19876':k==='x-requests-last'?'4':null}};
   if(String(u).includes('open-meteo'))return{ok:true,json:async()=>({hourly:hourly()})};throw new Error('?')};w.CSS={escape:s=>s};}});
 const w=dom.window;w.Date.now=()=>Date.parse('2026-12-10T17:00:00Z');
 setTimeout(()=>{const $=s=>w.document.querySelector(s);console.log(host,'key prefilled:',$('#okey').value);
  $('#oRefresh').click();setTimeout(()=>{console.log(' ostat:',$('#ostat').textContent.slice(0,240));console.log(' fallback open:',$('#ofallback').open);
   $('#wxbtn').click();setTimeout(()=>{console.log(' wx:',$('#wxstat').textContent.slice(0,200));console.log(' row:',w.document.querySelector('details.g summary').textContent.replace(/\s+/g,' ').slice(0,190));console.log(' fetches:',log.join(' | '));res()},300)},200)},400)})}
(async()=>{await run('dp9291-sys.github.io',false);await run('abc.claudeusercontent.com',true);process.exit(0)})();
