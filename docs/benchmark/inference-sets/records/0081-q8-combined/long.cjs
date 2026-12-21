// Check all long-answer subgroups directly against the unrounded wave data.
// An MTP step is kept intact. P95 is per forward step, not per token.
const fs=require('node:fs'),assert=require('node:assert/strict');
const read=p=>fs.readFileSync(__dirname+'/'+p,'utf8');
const runs=JSON.parse(read('round8.json')),s=JSON.parse(read('summary.json'));
const arms='ACDE',order='ACDEEDCA';
const sum=(a,f)=>a.reduce((n,x)=>n+f(x),0);
const round=n=>+n.toFixed(6);
const p95=x=>x.slice().sort((a,b)=>a-b)[Math.ceil(.95*x.length)-1];
const percent=(a,b)=>round((b/a-1)*100);
const ids=s.outputs.filter(t=>t.limit>16);
const steps=runs.map((r,i)=>{
  assert.equal(r.tag,s.trials[i].tag);
  const lines=read(r.tag+'.txt').split(/\r?\n/).filter(l=>l.startsWith('wave='));
  return lines.map((line,j)=>{
    const data=Array.from(line.matchAll(/\(([\d.]+), 1, (\d+), (\d+)\)/g),m=>({ms:+m[1],offered:+m[2],accepted:+m[3]})).slice(1);
    assert.equal(sum(data,k=>k.accepted+1),r.rows[j].gen);
    assert.ok(Math.abs(sum(data,k=>k.ms)-1000*r.rows[j].dt)<0.001);
    return data;
  });
});
function summarize(indices,sel) {
  const a=indices.flatMap(i=>runs[i].rows.filter(sel));
  const batch=indices.flatMap(i=>runs[i].rows.filter(sel).flatMap(x=>steps[i][x.id]));
  const total=k=>sum(a,x=>x[k]);
  const gen=total('gen'),seconds=total('dt'),first=total('first');
  const count=sum(batch,x=>x.offered),kept=sum(batch,x=>x.accepted);
  const ms=k=>round(total(k)/gen),core=k=>round(sum(a,x=>x.gen_core[k])/gen/1e6);
  const saves=sum(a,x=>x.gen_core.snapshots);
  assert.equal(kept+batch.length,gen);assert.equal(saves,count*30);
  return {requests:a.length,gen,seconds:round(seconds),decode:round(gen/seconds),
    meanFirstMs:round(first/a.length*1000),full:round((gen+a.length)/(seconds+first)),
    steps:batch.length,proposals:count,accepted:kept,snapshots:saves,
    stepP95:round(p95(batch.map(x=>x.ms))),ms:round(1000*seconds/gen),
    moe:ms('gen_moe'),coldWait:ms('gen_wait'),gpuWait:ms('gen_hot'),
    save:core('save'),linIn:core('lin_in'),linOut:core('lin_out'),
    kv:core('kv'),state:core('state'),head:ms('gen_head'),draft:ms('gen_draft')};
}
const result={};
for(const cap of [128,256,'long']){
  const filter=x=>cap==='long'?x.limit>16:x.limit===cap;
  const trials=runs.map((_,i)=>summarize([i],filter));
  const pooled={};
  for(const [i,arm] of [...arms].entries()){
    const g=pooled[arm]=summarize([i,7-i],filter);
    const key=cap==='long'?'long':'cap'+cap;
    assert.ok(Math.abs(g.decode-s.arms[arm].stats[key])<0.00001);
  }
  const byId=ids.filter(filter).map(q=>{
    const scores=Object.fromEntries([...arms].map((arm,i)=>[arm,summarize([i,7-i],r=>r.id===q.id).decode]));
    return {id:q.id,limit:q.limit,length:q.length,stop:q.stop,...scores,changeAE:percent(scores.A,scores.E)};
  });
  const deltas=Object.fromEntries(['AC','AD','AE','CE','DE'].map(key=>{
    const [u,v]=key.split(''),i=arms.indexOf(u),j=arms.indexOf(v);
    const effects=(a,b)=>Object.fromEntries(['decode','meanFirstMs','full','linIn','save','stepP95'].map(k=>[k,percent(a[k],b[k])]));
    return [key,{overall:effects(pooled[u],pooled[v]),forward:effects(trials[i],trials[j]),
      reverse:effects(trials[7-i],trials[7-j]),faster:byId.filter(x=>x[v]>x[u]).map(x=>x.id),
      slower:byId.filter(x=>x[v]<x[u]).map(x=>x.id)}];
  }));
  result[cap]={pooled,trials,byId,deltas};
}
console.log(JSON.stringify(result,null,2));
