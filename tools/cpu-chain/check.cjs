// Recompute CPU chain effects from frozen, paired per-batch records.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const root=process.argv[2]||'docs/benchmark/inference-sets/records/0017-cpu-chain';
const partial=process.argv.includes('--partial');
const file=f=>path.join(root,f);
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n').trim();
const hash=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const setPath=read(file('set.txt'));
const cases=read(setPath).split('\n').slice(1).map(l=>l.split('\t'));
const folder=path.dirname(setPath),prev=new Set();
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]/gu,'');
for(const f of fs.readdirSync(folder).filter(f=>f.endsWith('.tsv')&&f<path.basename(setPath))){
 for(const row of read(path.join(folder,f)).split('\n').slice(1))prev.add(clean(row.split('\t')[6]));
}
const prevCount=prev.size;
assert.equal(cases.length,32);
for(const [i,q] of cases.entries()){
 assert.equal(+q[1],i);assert(!prev.has(clean(q[6])));prev.add(clean(q[6]));assert(Buffer.byteLength(q[6])<=128);
}
const sum=(a,fn=x=>x)=>a.reduce((s,r,i)=>s+fn(r,i),0);
const avg=a=>sum(a)/a.length;
const sorted=a=>[...a].sort((x,y)=>x-y);
const median=a=>{const x=sorted(a);return (x[(x.length-1)>>1]+x[x.length>>1])/2};
const p95=a=>sorted(a)[Math.ceil(.95*a.length)-1];
const f=x=>+x.toFixed(3),pct=(x,y)=>f(100*(x/y-1));
const stages=[1,2,3,4,0];
const width=r=>r===0?0:1<<(r-1);
const batches=r=>r===0?10:32/width(r);
const label=r=>r===0?'mixed':'n'+width(r);
const logs=['first','reverse'];
let matched=0;
function parse(raw,pass,r){
 const n=batches(r),table=new Map();
 let g,a;
 for(const l of raw.split('\n')){
   if(l.startsWith('ARM ')){
     const [,arm,round,b]=l.split(' ').map(Number);
     assert.equal(r,round);assert(b>=0&&b<=n+1);assert(arm===0||arm===1);
     if(!table.has(b))table.set(b,{r,b,pass,first:arm,arms:[]});
     g=table.get(b);assert(!g.arms[arm]);
     g.arms[arm]=a={rows:[]};
   }else if(l.startsWith('TRACE ')||l.startsWith('LIVE ')){
     const [kind,round,b]=l.split(' ');
     assert.equal(+round,r);assert.equal(+b,g.b);
     a[kind]=JSON.parse(l.slice(l.indexOf('[')));
   }else if(l.startsWith('ROW\t')){
     const [,round,b,id,n,hits,stop,elapsed,end,steps,pos,saved,tokens,times,text]=l.split('\t');
     assert.equal(+round,r);assert.equal(+b,g.b);
     const ids=JSON.parse(tokens),ts=JSON.parse(times),q=cases[id];
     assert(ids.length>0&&ids.length===ts.length&&ts[0]>0&&ts.at(-1)<=+end&&+end<=+elapsed);
     assert(ts.every((x,j)=>j===0||x>=ts[j-1]));
     assert(+n+Number(q[3])<=128 && ids.length<=+q[3]);
     assert.equal(stop,ids.length===+q[3]?'limit':'eos');
     a.rows.push({id:+id,n:+n,hits:+hits,stop,ids,ts,text,us:+elapsed,end:+end,steps:+steps,pos:+pos,saved:+saved});
   }else assert.fail('Unexpected line '+l.slice(0,60));
 }
 assert.equal(table.size,n+2);
 for(const [b,g] of table){
   const expected=b===0?[]:b===n+1?[1]:cases.filter(q=>(r===0?+q[0]:Math.floor(+q[1]/width(r)))===b-1).map(q=>+q[1]);
   const first=r===1?Math.floor(Math.max(b-1,0)/4)%2:b%2;
   assert.equal(g.first,first^pass);assert.equal(g.arms.length,2);
   for(const a of g.arms){
     const t=a.TRACE;
     assert.equal(t.length,38);assert.equal(a.LIVE.length,9);assert.equal(a.LIVE[0],0);
     assert(t[1]<=t[0]&&t[18]<=t[6]&&t[18]<=t[1]);
     assert.equal(t[4],sum(t.slice(23)));assert.equal(t[6],sum(t.slice(23),(v,i)=>v*(i+1)));
     assert.equal(t[9]-t[8],t[10]-t[11]);assert.equal(t[20],0);
     assert.deepEqual(a.rows.map(r=>r.id),expected);
     if(!b)continue;
     const x=a.rows[0];assert(a.rows.every(y=>x.us===y.us&&x.steps===y.steps&&x.pos===y.pos));
     a.tokens=sum(a.rows,t=>t.ids.length);a.us=x.us;a.steps=x.steps;a.pos=x.pos;
     assert.equal(sum(a.LIVE),x.steps);
     if(g.r===1)assert.equal(x.steps+t[1],a.tokens+Number(x.stop==='eos'));
   }
   const answers=a=>a.rows.map(({id,n,hits,stop,ids,text})=>({id,n,hits,stop,ids,text}));
   assert.deepEqual(answers(g.arms[0]),answers(g.arms[1]),'output mismatch in pass '+pass+' round '+r+' batch '+b);
   matched+=expected.length;
 }
 return [...table.values()];
}
function shape(gs){
 return gs.map(g=>g.arms.map(a=>[a.rows.map(({id,n,hits,stop,ids,steps,pos,saved})=>[id,n,hits,stop,ids,steps,pos,saved]),a.LIVE,a.TRACE.filter((_,j)=>j!==13&&j!==14)]));
}
function metrics(gs,arm){
 const aa=gs.map(g=>g.arms[arm]),rows=aa.flatMap(a=>a.rows);
 const us=sum(aa,a=>a.us),tokens=sum(aa,a=>a.tokens);
 const first=rows.map(r=>r.ts[0]/1e3),end=rows.map(r=>r.end/1e3);
 const rates=aa.map(a=>a.tokens*1e6/a.us);
 const gaps=rows.flatMap(r=>r.ts.slice(1).map((v,i)=>(v-r.ts[i])/1e3));
 const live=Array.from({length:8},(_,i)=>sum(aa,a=>a.LIVE[i+1]));
 const h=k=>sum(aa,a=>a.TRACE[k]);
 return {us,tokens,tps:f(tokens*1e6/us),min:f(Math.min(...rates)),max:f(Math.max(...rates)),mean:f(avg(rates)),
  ttft:f(median(first)),ttft95:f(p95(first)),gap95:f(p95(gaps)),end95:f(p95(end)),
  steps:sum(aa,a=>a.steps),positions:sum(aa,a=>a.pos),proposed:h(0),accepted:h(1),offered:h(6),
  hiddenVerified:h(18),hints:h(4),cpuRows:h(19),decisionMs:f(h(14)/1e6),live,
  hist:Array.from({length:7},(_,i)=>h(i+23)),hits:sum(rows,r=>r.hits),hitCount:rows.filter(r=>r.hits).length,
  input:[Math.min(...rows.map(r=>r.n)),Math.max(...rows.map(r=>r.n))],eos:rows.filter(r=>r.stop==='eos').length};
}
function compare(gs){
 const prior=metrics(gs,0),chain=metrics(gs,1);
 return {prior,chain,gain:pct(prior.us,chain.us),saved:prior.steps-chain.steps,savedPct:-pct(chain.steps,prior.steps)||0};
}
function ci(rows){
 let seed=170017;const gains=[];
 for(let i=0;i<10000;i++){
  let a=0,b=0;
  for(let j=0;j<rows.length;j++){
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    const v=rows[Math.floor(seed/4294967296*rows.length)];
    a+=v.us[0];b+=v.us[1];
  }
  gains.push(pct(a,b));
 }
 gains.sort((a,b)=>a-b);
 return [gains[249],gains[9749]];
}
const output={setPath,sha:hash(setPath),prevCount,runs:[],stages:{}};
for(const pass of [0,1]){
 const name=logs[pass];
 if(!fs.existsSync(file(name+'.log'))&&partial)continue;
 const raw=read(file(name+'.log'));
 const header=raw.split('\n')[0];
 assert(header.includes('exit=0')&&header.endsWith('set='+output.sha.toUpperCase()));
 for(const s of ['cpu_threads=12 small_batch_cap=8 caller_pinned=true','repacked_isa=avx512vnni cpu_forecast=3','gpu_rows: 0','repacked_bytes: 2545867520'])assert(raw.includes(s),s);
 assert(raw.includes(stages.map(r=>read(file(name+'-'+r+'.txt'))).join('\n')));
 const ac=read(file(name+'.csv')).split('\n').slice(1).map(l=>l.split(',')[1]);
 output.runs.push({header,ac:[...new Set(ac)]});
}
console.log('Set',setPath,'deduplicated against',prevCount,'previous prompts');
for(const r of stages){
 const rr=[];
 for(const pass of [0,1]){
   const log=file(logs[pass]+'-'+r+'.txt');
   if(partial&&!fs.existsSync(log))break;
   rr.push(parse(read(log),pass,r));
 }
 if(!rr.length)continue;
 if(rr.length===2)assert.deepEqual(shape(rr[0]),shape(rr[1]),'non-timing trace changed, round '+r);
 const n=batches(r),sets=rr.map(run=>run.filter(g=>g.b>0&&g.b<=n));
 const flat=sets.flat(),phases=sets.map(compare);
 const rows=sets[0].map((g,i)=>{
  const arms=sets.map(s=>s[i].arms);
  const us=[0,1].map(a=>avg(arms.map(ar=>ar[a].us)));
  const modes=g.arms.map(a=>({steps:a.steps,pos:a.pos,live:a.LIVE.slice(1),accepted:a.TRACE[1],offered:a.TRACE[6],verified:a.TRACE[18]}));
  const prompts=g.arms[0].rows.map((q,j)=>({id:q.id,n:q.n,out:q.ids.length,hit:q.hits,stop:q.stop,first:[0,1].map(a=>f(avg(arms.map(ar=>ar[a].rows[j].ts[0]))/1000)),end:[0,1].map(a=>f(avg(arms.map(ar=>ar[a].rows[j].end))/1000))}));
  return {batch:g.b,prompts,tokens:g.arms[0].tokens,us,gain:pct(us[0],us[1]),saved:modes[0].steps-modes[1].steps,modes};
 });
 const all=compare(flat);
 const byOrder=[0,1].map(first=>compare(flat.filter(g=>g.first===first)).gain);
 const spread=ci(rows);
 const repeat=compare(rr.flatMap(run=>run.filter(g=>g.b===n+1)));
 const reduced=rows.filter(x=>x.saved>0).length,increased=rows.filter(x=>x.saved<0).length;
 const faster=rows.filter(x=>x.gain>0).length;
 const sections={};
 if(r===1 || r===0){
  const key=g=>r===1?cases[g.b-1][4]:String(g.arms[0].rows.length);
  for(const k of new Set(flat.map(key)))sections[k]=compare(flat.filter(g=>key(g)===k));
 }
 const requests=rows.flatMap(g=>g.prompts);
 const finish={};
 for(const style of ['all','short','brief','medium','long']){
  const items=requests.filter(t=>style==='all'||cases[t.id][4]===style);
  const slower=items.filter(t=>t.end[1]>t.end[0]);
  const tail=items.filter(t=>t.end[1]>1.1*t.end[0]);
  const changes=items.map(t=>pct(t.end[1],t.end[0]));
  finish[style]={n:items.length,slower:slower.length,slowerOver10pct:tail.map(t=>t.id),
   medianChange:f(median(changes)),p95Change:p95(changes),medianMs:[0,1].map(a=>f(median(items.map(t=>t.end[a]))))};
 }
 const breakEven={maxStepCostRise:pct(all.prior.steps,all.chain.steps),observedStepCostRise:pct(all.chain.us/all.chain.steps,all.prior.us/all.prior.steps)};
 output.stages[label(r)]={phases,all,byOrder,spread,repeat,reduced,increased,faster,sections,finish,breakEven,rows};
 const a=all.prior,b=all.chain;
 console.log(label(r),rr.length,'passes',a.tps,b.tps,'gain',all.gain,'CI',spread,'steps',a.steps/rr.length,b.steps/rr.length,'pos',a.positions/rr.length,b.positions/rr.length,'TTFT',a.ttft,b.ttft,'gap95',a.gap95,b.gap95,'gains',phases.map(x=>x.gain));
 if(process.argv.includes('--details')){
  console.log('first pass',JSON.stringify(phases[0]));
  console.log('reduced / increased / faster',reduced,increased,faster,'gain by order',byOrder);
 }
}
output.matchedPairs=matched;
console.log('matched pairs',matched);
if(!partial){
 assert.equal(matched,330);
 const iso=['prior','chain'].map(tag=>read(file('isolation-'+tag+'.log')));
 for(const log of iso){
  const m=log.match(/cancelled_after=(\d+) same_workspace_hit=(\d+) cross_workspace_hits=0/);
  assert(log.includes('exit=0')&&m&&+m[1]>=4&&+m[2]>0&&log.includes('confirmed='));
 }
 assert.equal(iso[0].split('confirmed=')[1],iso[1].split('confirmed=')[1]);
 if(process.argv.includes('--save'))fs.writeFileSync(file('summary.json'),JSON.stringify(output,null,2)+'\n',{flag:'wx'});
 if(fs.existsSync(file('summary.json')))assert.deepEqual(output,JSON.parse(read(file('summary.json'))));
}
