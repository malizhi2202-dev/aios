// Supplementary forward pair. Keep the original ADDA report and all rows.
const fs=require('node:fs'),assert=require('node:assert/strict'),cp=require('node:child_process');
const dir=__dirname+'/',read=f=>fs.readFileSync(dir+f,'utf8');
const old=JSON.parse(read('round4.json')),tags=old.map(x=>x.tag);
const extra=['q8-k42s96-mixed-off3','q8-k42xs96-mixed-quad3'];
const run=process.argv.includes('--run');
const write=(f,o)=>fs.writeFileSync(dir+f,JSON.stringify(o,null,2)+'\n',{flag:'wx'});
const shape=lines=>lines.filter(l=>l.startsWith('wave=')).map(l=>
  Array.from(l.matchAll(/\(([\d.]+), 1, (\d+), (\d+)\)/g),m=>m.slice(2)));
const sum=(xs,f)=>xs.reduce((a,x)=>a+f(x),0),total=(xs,k)=>sum(xs,x=>x[k]);
const round=x=>+x.toFixed(6);
const pct=(a,b)=>round((b/a-1)*100);
function metrics(rows){
  const gen=total(rows,'gen'),dt=total(rows,'dt'),first=total(rows,'first');
  const ms=f=>round(sum(rows,f)/gen);
  return {gen,decode:round(gen/dt),full:round((gen+rows.length)/(dt+first)),
    firstMs:round(first*1000/rows.length),linear:ms(x=>x.gen_core.lin_in/1e6),
    ple:ms(x=>x.gen_core.ple/1e6),access:ms(x=>x.gen_ple.access_ns/1e6),
    slow:sum(rows,x=>x.gen_ple.slow),moe:ms(x=>x.gen_moe),
    coldWait:ms(x=>x.gen_wait),hotWait:ms(x=>x.gen_hot)};
}
const lines=r=>read(r.tag+'.txt').split(/\r?\n/);
function stats(r){
  const log=lines(r),ref=lines(old[r.quad?1:0]);
  assert.equal(log[0],ref[0]);
  assert.deepEqual(shape(log),shape(ref));
  assert.deepEqual(r.diff,[]);
  for(const [j,row] of r.rows.entries())for(const k of ['id','gen','limit','gen_miss','pre_miss','gen_hits','pre_hits'])
    assert.equal(row[k],old[0].rows[j][k]);
  const points=read(r.tag+'.csv').trim().split(/\r?\n/).map(l=>l.split(','));
  const gaps=points.slice(1).map((a,i)=>Date.parse(a[0])-Date.parse(points[i][0]));
  const memory=points.map(a=>+a[2]).filter(v=>v>0&&v<=8192);
  const util=points.map(a=>+a[1]).filter(v=>v>=0&&v<=100);
  assert.ok(memory.length&&util.length&&gaps.every(Number.isFinite));
  const step=log.filter(l=>l.startsWith('wave=')).flatMap(l=>
    Array.from(l.matchAll(/\(([\d.]+), 1, \d+, \d+\)/g),m=>+m[1]).slice(1)).sort((x,y)=>x-y);
  return {tag:r.tag,wall:r.wall,cpuPct32:round(100*r.cpu/(32*r.wall)),peakGiB:r.peak,
    gpuPct:round(sum(util,v=>v)/util.length),maxMiB:Math.max(...memory),
    stepP95ms:step[Math.ceil(.95*step.length)-1],maxSampleGapMs:Math.max(...gaps),
    all:metrics(r.rows),short:metrics(r.rows.filter(x=>x.limit===16)),
    long:metrics(r.rows.filter(x=>x.limit===256))};
}
let runs;
for(const [i,t] of extra.entries()){
  if(run)cp.execFileSync(process.execPath,[dir+'run.cjs',t],{stdio:'inherit'});
  tags.push(t);
  runs=JSON.parse(cp.execFileSync(process.execPath,[dir+'check.cjs',...tags],{encoding:'utf8',maxBuffer:8<<20}));
  assert.deepEqual(runs.slice(0,4),old);
  const f='warm'+(i+1)+'.json';
  const r=runs.at(-1);
  if(run)write(f,r);else assert.deepEqual(JSON.parse(read(f)),r);
  stats(r);
}
const observations=runs.map(stats);
function pair(a,b){
  const x=observations[a],y=observations[b];
  const byId=runs[a].rows.map((row,i)=>{
    const d=runs[b].rows[i];
    return {id:i,limit:row.limit,decodePct:pct(d.dt,row.dt),firstPct:pct(row.first,d.first),
      linearPct:pct(row.gen_core.lin_in,d.gen_core.lin_in)};
  });
  return {a:x.tag,d:y.tag,comparable:Math.max(x.long.access,y.long.access)<0.30&&
    Math.abs(x.long.access-y.long.access)<=0.05,
    longPct:pct(x.long.decode,y.long.decode),linearPct:pct(x.long.linear,y.long.linear),
    shortPct:pct(x.short.decode,y.short.decode),decodePct:pct(x.all.decode,y.all.decode),
    fullPct:pct(x.all.full,y.all.full),firstPct:pct(x.all.firstMs,y.all.firstMs),byId};
}
const pairs=[pair(0,1),pair(3,2),pair(4,5)];
const confirmed=pairs.slice(1).every(p=>p.comparable&&p.longPct>0&&p.linearPct<0);
const report={observations,pairs,confirmed};
if(run)write('warm.json',report);
else assert.deepEqual(JSON.parse(read('warm.json')),report);
console.log(JSON.stringify({observations:observations.slice(4),pairs:pairs.map(({byId,...p})=>p),confirmed},null,2));
