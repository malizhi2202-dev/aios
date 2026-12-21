const fs = require('node:fs'), assert = require('node:assert/strict');
const d=__dirname+'/',n=Number(process.argv[2]||4);
const data=JSON.parse(fs.readFileSync(d+'mixed'+n+'.json','utf8'));
const labels=['B1','A1','A2','B2'];
const sum=(a,fn)=>a.reduce((s,r)=>s+fn(r),0);
const round=x=>+x.toFixed(5);
const rate=(a,b)=>(b/a-1)*100;
const q95=a=>a.slice().sort((a,b)=>a-b)[Math.ceil(a.length*.95)-1];
const cat=(i,c)=>data[i].rows.filter(r=>!c||r.limit===c);
function metrics(group,c){
 const rows=group.flatMap(i=>cat(i,c));
 const count=rows.length,gen=sum(rows,r=>r.gen),dt=sum(rows,r=>r.dt),first=sum(rows,r=>r.first);
 const per=k=>sum(rows,r=>r['gen_'+k])/gen;
 const win=k=>sum(rows,r=>r.gen_window[k]);
 const groups=win('groups'),hidden=win('hidden'),delayed=win('delayed');
 const span=win('span_ns')/1e6/gen,tail=win('tail_ns')/1e6/gen;
 const wait=per('wait'),gpu=per('hot'),moe=per('moe');
 assert.ok(tail<=wait+.0001);
 const out={count,gen,seconds:dt,decode:gen/dt,full:(gen+count)/(dt+first),
  firstMs:first/count*1000,firstP95:q95(rows.map(r=>1000*r.first)),tokenMs:dt*1e3/gen,moe,
  groups,delayed,hidden,hiddenPct:100*hidden/groups,span,tail,maskedPct:100*(1-tail/span),
  wait,collector:wait-tail,gpu,waitAndGpu:wait+gpu,dense:per('dense_ms'),hits:per('hit_ms'),
  cold:per('cold_ms'),head:per('head'),draft:per('draft'),other:per('other_ms')};
 return Object.fromEntries(Object.entries(out).map(([k,v])=>[k,round(v)]));
}
const sizes=[0,16,256];
const result={};
for(const size of sizes){
 const t=result[size||'all']={};
 for(let i=0;i<n;i++){
  assert.deepEqual(data[i].diff,[]);
  t[labels[i]]=metrics([i],size);
  const rows=cat(i,size);
  assert.equal(rows.length,size===16?24:size===256?8:32);
  for(const [j,r] of rows.entries()){
    const ref=cat(0,size)[j];
    for (const key of ['id','limit','gen','pre_miss','gen_miss','gen_layers','gen_hits','gen_cold'])assert.equal(r[key],ref[key]);
    assert.equal(r.gen_window.groups,ref.gen_window.groups);
  }
 }
 if(n===4){
   t.hotFirst=metrics([1,2],size);t.coldFirst=metrics([0,3],size);
   const a=t.hotFirst,b=t.coldFirst;
   t.delta={forward:round(rate(t.A2.decode,t.B2.decode)),reverse:round(rate(t.A1.decode,t.B1.decode))};
   for(const k of ['decode','full','firstMs','moe','wait','gpu','tail','waitAndGpu','span','hits','cold'])t.delta[k]=round(rate(a[k],b[k]));
   const pairs=cat(0,size).map((r,j)=>{
    const time=ids=>sum(ids,i=>cat(i,size)[j].dt);
    const base=time([1,2]),cold=time([0,3]);
    return {id:r.id,base:round(base),cold:round(cold),pct:round(rate(cold,base)),
     excluding:round(rate(b.seconds-cold,a.seconds-base))};
   });
   t.byId=pairs;
   t.slower=pairs.filter(p=>p.pct<0).map(p=>p.id);
 }
}
const runs=data.map(r=>{
 const samples=fs.readFileSync(d+r.tag+'.csv','utf8').trim().split(/\r?\n/).map(s=>s.split(',').map(v=>Number(v.trim())));
 const valid=samples.filter(a=>a[1]>=0&&a[1]<=100),mem=samples.map(a=>a[2]).filter(x=>x>=0&&x<=8192);
 return {tag:r.tag,seconds:r.wall,cpuSeconds:r.cpu,loadMs:r.loadMs,peakGiB:r.peak,intervalP95:r.p95,
  gpuMeanPct:valid.length?round(sum(valid,v=>v[1])/valid.length):null,valid:valid.length,samples:samples.length,cardPeakMiB:mem.length?Math.max(...mem):null,
  gpuVectors:r.gpuVectors,misses:r.misses,attempted:r.attempted,accepted:r.accepted};
});
console.log(JSON.stringify({result,runs},null,2));
