// Post-hoc diagnostic. Preserve every measured value in the main comparison.
// Show sensitivity to each individual prompt, not a replacement benchmark.
const fs=require('node:fs'),assert=require('node:assert/strict');
const read=f=>fs.readFileSync(__dirname+'/'+f,'utf8');
const runs=JSON.parse(read('round8.json')),arms='ACDE';
const caps=[128,256];
const sum=(xs,f)=>xs.reduce((s,x)=>s+f(x),0);
const round=n=>+n.toFixed(6);
const change=(a,b)=>round(100*(b/a-1));
const rows=runs.map(r=>{
  const waves=read(r.tag+'.txt').split(/\r?\n/).filter(s=>s.startsWith('wave='));
  const long=r.rows.filter(row=>row.limit>16).map(x=>{
    const steps=Array.from(waves[x.id].matchAll(/\(([\d.]+), 1, (\d+), (\d+)\)/g),m=>+m[1]).slice(1);
    const peak=Math.max(...steps),ms=k=>round(x['gen_'+k]/x.gen);
    assert.ok(Math.abs(sum(steps,t=>t)-x.dt*1000)<0.001);
    return {id:x.id,limit:x.limit,tokens:x.gen,seconds:x.dt,decode:round(x.gen/x.dt),total:round(x.dt*1000/x.gen),
      peak:round(peak),peakStep:steps.indexOf(peak)+1,over300:steps.filter(t=>t>300).length,
      ple:round(x.gen_core.ple/1e6/x.gen),linear:round(x.gen_core.lin_in/1e6/x.gen),
      moe:ms('moe'),gpuWait:ms('hot'),coldWait:ms('wait'),hit:ms('hit_ms'),head:ms('head'),draft:ms('draft')};
  });
  return {tag:r.tag,long};
});
const speed=a=>sum(a,x=>x.tokens)/sum(a,x=>x.seconds);
const sensitivity={};
for(const cap of [...caps,'long']){
  const test=x=>cap==='long'||x.limit===cap;
  const ids=rows[0].long.filter(test).map(x=>x.id);
  sensitivity[cap]=[null,...ids].map(omit=>{
    const v=Object.fromEntries([...arms].map((a,i)=>{
      const kept=[...rows[i].long,...rows[7-i].long].filter(x=>test(x)&&x.id!==omit);
      return [a,round(speed(kept))];
    }));
    return {omit,...v,AC:change(v.A,v.C),AD:change(v.A,v.D),AE:change(v.A,v.E)};
  });
}
console.log(JSON.stringify({rows,sensitivity},null,2));
