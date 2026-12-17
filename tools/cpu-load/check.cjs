// Validate raw rows, timings, admission & output determinism, without running the model.
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const root=process.argv[2]||'docs/benchmark/inference-sets/records/0018-cpu-load';
const read=f=>fs.readFileSync(f,'utf8').trim().replaceAll('\r\n','\n');
const get=f=>read(root+'/'+f);
const testing=process.argv.includes('--partial');
const high=fs.existsSync(root+'/high.txt');
const set=get('set.txt'),dir=path.dirname(set),base=path.basename(set);
const hash=crypto.createHash('sha256').update(fs.readFileSync(set)).digest('hex').toUpperCase();
const parse=file=>read(file).split('\n').slice(1).map(l=>l.split('\t'));
const qs=parse(set);
const norm=q=>q.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]/gu,'');
const old=fs.readdirSync(dir).filter(f=>f.endsWith('.tsv')&&f<base).flatMap(f=>parse(dir+'/'+f));
const seen=new Set(old.map(q=>norm(q[6])));
assert.equal(qs.length,32);
qs.forEach((q,i)=>{assert.equal(+q[1],i);assert(!seen.has(norm(q[6]))&&Buffer.byteLength(q[6])<=128);seen.add(norm(q[6]));});
const plan=[[1,8,7,1,32]],scale=[];
for(const c of [8,12,16]){
 plan.push([c,c,7,1,32]);
 for(const w of (c===8?[12,16,24]:c===12?[16,24]:[24,32]))for(const d of [1,3,7])plan.push([c,w,d,0,32]);
 plan.push([c,c===16?32:24,7,1,32]);
}
for(const c of [8,12,16,24,32,48,64]){
 scale.push([c,c,7,1,128]);if(c!==64)scale.push([c,Math.min(2*c,64),7,1,128]);
}
scale.forEach((p,i)=>plan.splice(1+3*i,0,p));
assert.equal(plan.length,41);
if(high){
 plan.length=1;
 for(const [c,w] of [[24,48],[32,64],[48,64]]){
  plan.push([c,c,7,1,96]);
  for(const d of [1,3,7])plan.push([c,w,d,0,96]);
 }
 plan.splice(1,0,[8,8,7,1,96]);
 plan.splice(8,0,[64,64,7,1,96]);
 assert.equal(plan.length,15);
}
const sum=a=>a.reduce((p,q)=>p+q,0);
const pct=(a,p=.5)=>a.length?[...a].sort((a,b)=>a-b)[Math.ceil(a.length*p)-1]:null;
const speed=(t,u)=>u>0?t*1e6/u:null;
function readRun(arm,i){
 const name=arm+'-'+String(i).padStart(2,'0')+'.txt';
 if(testing&&!fs.existsSync(root+'/'+name))return null;
 const lines=get(name).split('\n'),line=lines.shift(),header=line.split('\t');
 assert.equal(header[0],'CASE');
 const [c,w,d,p,n,t,us,f,pos,proposed,accepted,offered,verified,headNs,rows,maxPos]=header.slice(1,-1).map(Number);
 assert.deepEqual([c,w,d,p,n],plan[i]);
 const depths=JSON.parse(header.at(-1));
 assert.equal(sum(depths.map((v,j)=>v*j)),offered);
 assert.equal(sum(depths.slice(d+1)),0);
 const steps=[],requests=[];
 for(const l of lines){
  const fields=l.split('\t');
  if(fields[0]==='STEP'){
   const a=JSON.parse(fields[1]);
   const [start,end,sent,done,after,toks,positions,proposals,hits,hints,vfy,fw,mix]=a;
   assert.equal(a.length,13);
   assert.equal(sent,Math.min(done+c,n));assert.equal(done,steps.at(-1)?.[4]||0);
   assert(after>=done&&after<=sent&&start>=(steps.at(-1)?.[1]||0)&&end>=start&&us>=end);
   assert(positions<=64&&hits<=proposals&&hints<=proposals&&vfy<=hints&&toks<=w&&mix<=1&&fw<=1);
   steps.push(a);continue;
  }
  assert.equal(fields[0],'ROW');assert.equal(fields.length,11);
  const [id,ws,inputs,hits,start,end]=fields.slice(1,7).map(Number),q=qs[id%32],limit=+q[3];
  const stop=fields[7],ids=JSON.parse(fields[8]),ts=JSON.parse(fields[9]);
  assert.equal(id,requests.length);assert.equal(ws,+q[2]+1000*Math.floor(id/32));
  assert(inputs>0&&inputs+limit<=128&&hits<=inputs&&hits>=0);
  assert.equal(ids.length,ts.length);assert(ids.length<=limit);
  assert.equal(stop,ids.length===limit?'limit':'eos');
  assert(start<=end&&end<=us);assert(ts.every((v,k)=>v>=(k?ts[k-1]:start)&&v<=end));
  assert(ids.every(v=>Number.isInteger(v)&&v>=0&&v<151643));
  requests.push({id,ws,inputs,hits,stop,ids,answer:fields[10],ts,start,end,
   first:ts.length?(ts[0]-start)/1000:null,elapsed:(end-start)/1000,gaps:ts.slice(1).map((x,k)=>(x-ts[k])/1000)});
 }
 assert.equal(steps.at(-1)[4],n);
 assert.equal(requests.length,n);assert.equal(sum(requests.map(r=>r.ids.length)),t);
 assert.deepEqual([5,6,7,8,9,10,11].map(k=>sum(steps.map(s=>s[k]))),[t,pos,proposed,accepted,offered,verified,f]);
 assert.equal(Math.max(...steps.map(s=>s[6])),maxPos);
 // Check admission, token and completion timestamps against every pass.
 // Adjacent steps can share a microsecond. Consume each event exactly once.
 const emitted=requests.flatMap(r=>r.ts).sort((a,b)=>a-b);
 const completed=requests.map(r=>r.end).sort((a,b)=>a-b);
 let sent=0,offset=0;
 for(const [a,b,r,before,after,nt] of steps){
  assert(requests.slice(sent,r).every(row=>row.start>=a&&row.start<=b));
  sent=r;
  assert(completed.slice(before,after).every(x=>x>=a&&x<=b));
  assert(emitted.slice(offset,offset+nt).every(x=>x>=a&&x<=b));
  offset+=nt;
 }
 assert.equal(offset,emitted.length);
 const deterministic=[...header.slice(1,7),...header.slice(8,14),...header.slice(15),steps.map(s=>s.slice(2)),requests.map(r=>[r.ws,r.inputs,r.hits,r.stop,r.ids,r.answer])];
 return {name,line,i,c,w,d,p,n,t,us,f,pos,proposed,accepted,offered,verified,headNs,rows,maxPos,depths,steps,requests,deterministic};
}

const ref=readRun('first',0);
if(!ref){console.log('waiting for single-request reference');process.exit(0);}
const runs=plan.map((_,i)=>[i?readRun('first',i):ref,readRun('reverse',i)].filter(Boolean));
const signature=r=>[r.inputs,r.stop,r.ids,r.answer];
const mismatches=[];
let checked=0,tokenChecks=0,hitRequests=0;
function phase(run,select){
 const records=run.steps.filter(select);
 const col=k=>sum(records.map(s=>s[k]));
 const duration=sum(records.map(s=>s[1]-s[0]));
 const ms=records.map(s=>(s[1]-s[0])/1000);
 return {us:duration,t:col(5),f:col(11),pos:col(6),proposed:col(7),accepted:col(8),offered:col(9),verified:col(10),
   mixed:col(12),completed:sum(records.map(s=>s[4]-s[3])),p50:pct(ms),p95:pct(ms,.95),tps:speed(col(5),duration)};
}
function stats(reqs){
 const first=reqs.map(r=>r.first).filter(v=>v!==null);
 const elapsed=reqs.map(r=>r.elapsed),gaps=reqs.flatMap(r=>r.gaps);
 return {n:reqs.length,hits:reqs.filter(r=>r.hits>0).length,ttft:pct(first),ttft95:pct(first,.95),
   p50:pct(elapsed),p95:pct(elapsed,.95),max:pct(elapsed,1),gap95:pct(gaps,.95),gapMax:pct(gaps,1),
   requestRate:pct(reqs.map(r=>r.ids.length*1000/r.elapsed))};
}
function summarize(pair,i){
 if(!pair.length)return null;
 const a=pair[0],{c,w,d,p,n,t,f,pos,proposed,accepted,offered,verified,depths,rows,maxPos}=a;
 if(pair.length===2){
  const digest=b=>crypto.createHash('sha256').update(JSON.stringify(b.deterministic)).digest('hex');
  assert.equal(digest(a),digest(pair[1]),'reverse order '+i);
 }
 const reqs=pair.flatMap(r=>r.requests);
 for(const run of pair)for(const r of run.requests){
  const expected=ref.requests[r.id%32];
  if(JSON.stringify(signature(expected))!==JSON.stringify(signature(r))){
   const at=Array.from({length:Math.max(r.ids.length,expected.ids.length)},(_,j)=>j).find(j=>r.ids[j]!==expected.ids[j]);
   mismatches.push({name:run.name,id:r.id,at,ref:expected.ids[at],got:r.ids[at]});
  }
  if(run!==ref){checked++;tokenChecks+=r.ids.length;}
  if(r.hits>0)hitRequests++;
 }
 const all=pair.map(r=>({us:r.us,tps:speed(t,r.us),headMs:r.headNs/1e6,
    full:phase(r,s=>s[2]-s[3]===c),
    rolling:phase(r,s=>s[2]-s[3]===c&&s[3]>0),
    tail:phase(r,s=>s[2]-s[3]<c)}));
 const combine=key=>{
  const parts=all.map(r=>r[key]),u=sum(parts.map(z=>z.us));
  const {t,f,pos,accepted,proposed,offered,verified,mixed,completed}=parts[0];
  return {t,f,pos,accepted,proposed,offered,verified,mixed,completed,tps:speed(t*parts.length,u),us:u/parts.length};
 };
 const tps=speed(t*pair.length,sum(all.map(r=>r.us)));
 const groups={};
 for(const k of ['short','brief','medium','long'])groups[k]=stats(reqs.filter(r=>qs[r.id%32][4]===k));
 for(const k of [16,32,48,64])groups[k]=stats(reqs.filter(r=>+qs[r.id%32][3]===k));
 groups.hit=stats(reqs.filter(r=>r.hits>0));
 groups.cold=stats(reqs.filter(r=>r.hits===0));
 groups.first=stats(reqs.filter(r=>r.id<32));
 groups.cycles=stats(reqs.filter(r=>r.id>=32));
 groups.initial=stats(reqs.filter(r=>r.id<c));
 groups.refills=stats(reqs.filter(r=>r.id>=c));
 groups.shortInput=stats(reqs.filter(r=>r.inputs<=20));
 groups.longInput=stats(reqs.filter(r=>r.inputs>20));
 const perQuestion=qs.map((q,id)=>stats(reqs.filter(r=>r.id%32===id)));
 return {i,c,w,d,p,n,t,f,pos,proposed,accepted,offered,verified,depths,rows,maxPos,tps,lane:tps/c,
   full:combine('full'),rolling:combine('rolling'),tail:combine('tail'),details:all,latency:stats(reqs),groups,perQuestion};
}
const cells=runs.map(summarize).filter(Boolean);
const resources=[];
if(!testing){
 assert.equal(cells.length,plan.length);
 for(const [k,arm] of ['first','reverse'].entries()){
  const log=get(arm+'.log');
  assert(log.includes('exit=0')&&log.includes('set='+hash)&&log.includes('cpu_threads=12 small_batch_cap=8 caller_pinned=true')&&log.includes('repacked_isa=avx512vnni cpu_forecast=3'));
  assert(/STRESS busy=1 cancelled=\[.+?\] completed=64 cross=0 same=[1-9]\d* replay=/.test(log));
  const tags=runs.map((r,i)=>String(i).padStart(2,'0')+'\t'+r[k].line);
  assert.deepEqual(log.split('\n').filter(l=>/^\d\d\tCASE\t/.test(l)),k?tags.reverse():tags);
  const meta=log.match(/peak=(\d+) privatePeak=(\d+) cpu=([\d.]+) started=(\S+) finished=(\S+)/);
  const samples=get(arm+'.csv').split('\n').slice(1).map(s=>s.split(','));
  resources.push({arm,peak:+meta[1],privatePeak:+meta[2],cpu:+meta[3],start:meta[4],end:meta[5],
    wall:(Date.parse(meta[5])-Date.parse(meta[4]))/1000,power:[...new Set(samples.map(s=>s[1]))],samples:samples.length});
 }
 const iso=['prior','chain'].map(n=>get('isolation-'+n+'.log'));
 for(const log of iso){
  const m=log.match(/cancelled_after=(\d+) same_workspace_hit=(\d+) cross_workspace_hits=0/);
  assert(log.includes('exit=0')&&m&&+m[1]>=4&&+m[2]>0&&log.includes('confirmed='));
 }
 assert.equal(iso[0].split('confirmed=')[1],iso[1].split('confirmed=')[1]);
 assert.equal(checked,high?2720:5088);
}
const output={set,previous:old.length,checked,tokenChecks,hitRequests,mismatches,resources,
  reference:ref.requests.map(r=>[r.inputs,r.ids.length,r.stop]),cells};
if(process.argv.includes('--save')&&!testing)fs.writeFileSync(root+'/summary.json',JSON.stringify(output,null,2)+'\n',{flag:'wx'});
if(!testing&&fs.existsSync(root+'/summary.json'))assert.deepEqual(output,JSON.parse(get('summary.json')));
if(process.argv.includes('--json')){console.log(JSON.stringify(output));process.exitCode=0;}
else {
console.log('cells',cells.length,'runs',runs.flat().length,'checked',checked,'tokens',tokenChecks,'hits',hitRequests,'mismatches',mismatches.length);
if(mismatches.length)console.log(mismatches.slice(0,3));
for(const z of cells)console.log([z.i,z.c,z.w,z.d,z.p,z.n,z.f,z.full.f,z.full.proposed,z.full.accepted,z.tps.toFixed(2),z.full.tps.toFixed(2),z.rolling.tps?.toFixed(2),z.latency.ttft95.toFixed(0)].join(' '));
}
