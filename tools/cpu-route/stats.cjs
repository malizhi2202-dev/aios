const fs=require('node:fs'),assert=require('node:assert/strict');
const root=process.argv[2]||'output/cpu-route';
const s=JSON.parse(fs.readFileSync(root+'/fresh-summary.json'));
const f=x=>x.toFixed(2),diff=(x,y)=>100*(x/y-1);
const cell=(a,c)=>s.cells.find(x=>x.arm===a&&x.c===c);
for(const c of [1,4,8,48,64]){
 const r=cell('route',c);
 console.log('slots',c,'requests',r.n,'tokens',r.t,'positions',r.positions,'full',r.loaded.steps+'/'+r.forwards,'time%',f(100*r.loaded.share),'outputs',r.loaded.tokens);
 for(const arm of ['main','flow','lean','route']){
   const b=cell(arm,arm==='main'?Math.min(c,8):c);
   console.log(arm,b.c,'all/full',f(b.tps),f(b.loaded.tps),'TTFT95/e2e95',f(b.latency.ttft95/1000),f(b.latency.p95/1000),'forwards',b.forwards);
   if(arm==='route')continue;
   for(const k of b.c===c?['all','full']:['all']){
      const x=k==='all'?r:r.loaded,y=k==='all'?b:b.loaded;
      const p=x.rounds.map((v,i)=>diff(v,y.rounds[i]));
      assert.equal(p.length,4);
      console.log(k,f(diff(x.tps,y.tps)),p.map(f).join('/'),p.filter(z=>z>0).length+'/4');
   }
 }
 console.log('nondefault',r.switches.map(h=>r.forwards*36-(h[0]||0)).join('/'));
}
console.log('power',Array.from(new Set(s.resources.flatMap(x=>x.ac))));
for(const a of ['main','flow','lean','route'])console.log(a,'peak GiB',f(Math.max(...s.resources.filter(x=>x.arm===a).map(x=>x.peak))/2**30));
console.log('prior',s.previous,'range',Math.min(...s.inputs.map(x=>x[1])),Math.max(...s.inputs.map(x=>x[1])),'eos',s.inputs.filter(x=>x[3]).length);
