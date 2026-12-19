const fs=require('node:fs');
const assert=require('node:assert/strict');
const out={};
for(const name of ['candidate','long-candidate']){
  const groups=out[name]={};
  let n=0;
  for(const line of fs.readFileSync(__dirname+'/'+name+'.txt','utf8').split(/\r?\n/)){
    if(line.startsWith('request=')) n=JSON.parse(line.split(' ids=')[1]).length;
    if(!line.startsWith('pos=')) continue;
    const v=Object.fromEntries([...line.matchAll(/(\w+)=([^ ]+)/g)].map(([,k,s])=>[k,+s]));
    if(v.bonus || v.cached)continue;
    assert.equal(v.row_calls+v.col_calls+v.shared,320*(1+v.attempted));
    assert.equal(v.row_reads+v.col_reads,v.misses+v.guesses-v.correct);
    const width=v.pos<n?'prefill':String(1+v.attempted);
    const g=groups[width]??={steps:0,row_reads:0,col_reads:0,row_calls:0,col_calls:0,shared:0};
    g.steps++;
    for(const k of ['row_reads','col_reads','row_calls','col_calls','shared'])g[k]+=v[k];
  }
  for(const g of Object.values(groups)){
    g.col_read_pct=100*g.col_reads/Math.max(1,g.row_reads+g.col_reads);
    g.col_call_pct=100*g.col_calls/(g.row_calls+g.col_calls);
  }
}
console.log(JSON.stringify(out,(_,v)=>typeof v==='number'?+v.toFixed(3):v,2));
