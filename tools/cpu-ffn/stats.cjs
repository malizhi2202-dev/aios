const root=process.argv[2]||'output/cpu-ffn';
const fs=require('fs');
const f=x=>x.toFixed(2),pct=(x,y)=>f(100*(x/y-1))+'%';
for(const stage of ['replay','mixed','fresh']){
 const file=root+'/'+stage+'-summary.json';
 if(!fs.existsSync(file))continue;
 const s=JSON.parse(fs.readFileSync(file));
 const target=stage==='replay'?'fast':'flow',control=stage==='mixed'?'fast':'pick';
 console.log(stage,'main',control,target,'vs main, vs control, F, positions, TTFT95, P95, rounds vs main, rounds vs control');
 for(const z of s.cells.filter(r=>r.arm===target)){
  const match=(k,c)=>s.cells.find(r=>r.arm===k&&r.c===c&&r.kind===z.kind);
  const a=match('main',Math.min(8,z.c)),b=match(control,z.c);
  const trio=[a,b,z];
  const series=fn=>trio.map(fn).join('/');
  console.log(z.kind,z.c,series(t=>f(t.tps)),pct(z.tps,a.tps),pct(z.tps,b.tps),series(t=>t.forwards),series(t=>t.positions),series(t=>f(t.latency.ttft95/1000)),series(t=>f(t.latency.p95/1000)),...[a,b].map(r=>z.rounds.map((t,i)=>pct(t,r.rounds[i])).join('/')));
 }
 console.log('range',Math.min(...s.inputs.map(r=>r[1])),Math.max(...s.inputs.map(r=>r[1])),'EOS',s.inputs.filter(r=>r[3]).length,'peak GiB',s.resources.map(r=>r.arm+' '+f(r.peak/2**30)+' '+r.ac));
}
