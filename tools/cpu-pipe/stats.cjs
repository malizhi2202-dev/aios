const fs=require('fs'),root=process.argv[2]||'output/cpu-pipe';
const s=JSON.parse(fs.readFileSync(root+'/fresh-summary.json'));
const f=x=>x.toFixed(2);
const change=(x,y)=>f(100*(x/y-1));
const cell=(k,c)=>s.cells.find(r=>r.arm===k&&r.c===c);
console.log('arm, width, pooled, first/second, vs main, vs flow, paired vs flow, TTFT95, total95, forwards, max RSS GiB');
for(const r of s.cells){
 const a=cell('main',Math.min(r.c,8)),b=cell('flow',r.c);
 const peak=Math.max(...s.resources.filter(x=>x.arm===r.arm).map(x=>x.peak));
 console.log(r.arm,r.c,f(r.tps),r.rounds.map(f).join('/'),change(r.tps,a.tps),change(r.tps,b.tps),r.rounds.map((v,i)=>change(v,b.rounds[i])).join('/'),f(r.latency.ttft95/1000),f(r.latency.p95/1000),r.forwards,f(peak/2**30));
}
console.log('previous',s.previous,'range',Math.min(...s.inputs.map(x=>x[1])),Math.max(...s.inputs.map(x=>x[1])),'EOS',s.inputs.filter(x=>x[3]).length,'power',Array.from(new Set(s.resources.flatMap(r=>r.ac))));
