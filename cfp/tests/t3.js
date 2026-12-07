const {JSDOM}=require('jsdom');const fs=require('fs');
const html=fs.readFileSync('../board/index.html','utf8');const data=fs.readFileSync('../board/cfp.json','utf8');
const fake={dailyForecast:[{date:'2026-12-18T07:00:00-07:00',day:{temperature:41,realFeelValue:38,precipValue:10,snowProbabilityValue:5,longPhrase:'Partly sunny',extended:{wind:'NW 8 mph',gusts:'15 mph'}},night:{temperature:27,realFeelValue:19,precipValue:45,snowProbabilityValue:45,longPhrase:'Cloudy with flurries',extended:{wind:'N 12 mph',gusts:'24 mph'}}},
 {date:'2026-12-19T07:00:00-05:00',day:{temperature:44,realFeelValue:40,precipValue:20,snowProbabilityValue:0,longPhrase:'Cloudy, breezy',extended:{wind:'W 14 mph',gusts:'28 mph'}},night:{temperature:35,precipValue:0,extended:{wind:'W 5 mph',gusts:'9 mph'}}}]};
const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,url:'https://example.org/',beforeParse(w){w.fetch=async u=>{if(u==='cfp.json')return{json:async()=>JSON.parse(data)};throw new TypeError('blocked by CSP')};w.CSS={escape:s=>s};
 w.claude={use:async n=>n==='mcp'?{callTool:async(s,t,i)=>{calls.push(i.queryParams.locationKey);return{payload:fake}}}:null};}});
const calls=[];const w=dom.window;w.console.log=(...a)=>console.log('[page]',...a);
// pretend today is Dec 12 so first-round games are in window
const RealNow=Date.now;w.Date.now=()=>Date.parse('2026-12-12T17:00:00Z');
setTimeout(async()=>{w.document.querySelector('#wxbtn').click();setTimeout(()=>{console.log('calls',calls);console.log('STAT',w.document.querySelector('#wxstat').textContent);
 for(const s of w.document.querySelectorAll('details.g summary'))console.log(s.textContent.replace(/\s+/g,' ').trim().slice(0,140));
 const d=w.document.querySelector('details.g');d.open=true;d.dispatchEvent(new w.Event('toggle'));setTimeout(()=>{console.log([...d.querySelectorAll('.note')].map(n=>n.textContent).find(t=>t.includes('Scoring')));process.exit(0)},100)},300)},500);
