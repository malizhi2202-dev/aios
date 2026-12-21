// Read only recorded trial outputs. Wall time includes initialization.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const read = file=>fs.readFileSync(__dirname+'/'+file,'utf8');
const runs = JSON.parse(read('round4.json'));
const sum = values=>values.reduce((a,b)=>a+b,0);
const round = x=>Number(x.toFixed(5));
const avg = (xs,key)=>round(sum(xs.map(x=>x[key]))/xs.length);
const quantile = (xs,p)=>xs.slice().sort((a,b)=>a-b)[Math.ceil(xs.length*p)-1];
const meta = r=>JSON.parse(read(r.tag+'.txt').split('\n')[0]);
const baseline=meta(runs[0]);
for (const [i,r] of runs.entries()) {
  const mode=['0','decode','decode','0'][i];
  assert.deepEqual(meta(r), {...baseline,opts:{...baseline.opts,AIOS_LAB_COLD_FUSE:mode}});
  assert.deepEqual(r.diff,[]);
  assert.equal(r.rows.length,32);
  for(const key of ['attempted','accepted','routed','gpuVectors','all','gen','misses'])
    assert.equal(r[key],runs[0][key],key);
  for(const [j,row] of r.rows.entries()) {
    for(const key of ['id','gen','limit','pre_miss','gen_miss'])
      assert.equal(row[key],runs[0].rows[j][key],key);
    assert.ok(row.pre_hot>=0 && row.gen_hot>=0);
  }
}
function phases(rows) {
  const total = key => sum(rows.map(x=>x[key]));
  const seconds = key=>round(total(key)*1e-3);
  function split(prefix,time) {
    const prefixSum = key=>seconds(prefix+'_'+key);
    const wait=prefixSum('wait'), hot=prefixSum('hot');
    return {seconds:round(time),misses:total(prefix+'_miss'),callbacks:total(prefix+'_fuse'),
      wait,waitPct:round(100*wait/time),hot,hotPct:round(100*hot/time),
      moe:prefixSum('moe'),head:prefixSum('head'),draft:prefixSum('draft')};
  }
  return {requests:rows.length,gen:total('gen'),decode:round(total('gen')/total('dt')),
    first:split('pre',total('first')),generation:split('gen',total('dt'))};
}
function group(rs) {
  const rows=rs.flatMap(r=>r.rows);
  const gaps=[],memory=[];
  for(const r of rs){
    const log=read(r.tag+'.txt').split(/\r?\n/);
    for(const l of log.filter(l=>l.startsWith('wave='))){
      const times=Array.from(l.matchAll(/\(([\d.]+), \d+, \d+, \d+\)/g),m=>Number(m[1]));
      assert.ok(times.length>0);
      gaps.push(...times.slice(1));
    }
    const samples=read(r.tag+'.csv').trim().split(/\r?\n/).map(l=>Number(l.split(',')[2])).filter(x=>x>0&&x<=8192);
    assert.ok(samples.length);
    memory.push(Math.max(...samples));
  }
  const total = key=>sum(rs.map(r=>r[key]));
  return {overall:phases(rows),short:phases(rows.filter(x=>x.limit===16)),extended:phases(rows.filter(x=>x.limit===64)),
    ttftP50:round(quantile(rows.map(x=>x.first),.5)),ttftP95:round(quantile(rows.map(x=>x.first),.95)),
    stepP95ms:round(quantile(gaps,.95)),withInput:round(total('all')/total('sec')),withStartup:round(total('all')/total('wall')),
    wall:avg(rs,'wall'),cpu:avg(rs,'cpu'),maxPeakGiB:Math.max(...rs.map(r=>r.peak)),devicePeakMiB:Math.max(...memory)};
}
const off=group([runs[0],runs[3]]),decode=group([runs[1],runs[2]]);
const change=(a,b)=>round(100*(b/a-1));
const deltaPct={};
for(const k of ['overall','short','extended'])deltaPct[k]=change(off[k].decode,decode[k].decode);
for(const k of ['withInput','withStartup','cpu','stepP95ms'])deltaPct[k]=change(off[k],decode[k]);
const trials=runs.map(r=>({tag:r.tag,decode:r.decode,short:phases(r.rows.filter(x=>x.limit===16)).decode,
  extended:phases(r.rows.filter(x=>x.limit===64)).decode,cpu:r.cpu,wall:r.wall}));
// Same request IDs and lengths within each pair. Two paired observations per
// prompt are not independent, so retain each direction rather than pooling wins.
function paired(a,b,limit){
  const ids=a.rows.flatMap((row,i)=>row.limit===limit?[i]:[]);
  const speedups=ids.map(i=>change(b.rows[i].dt,a.rows[i].dt));
  return {limit,count:ids.length,faster:speedups.filter(v=>v>0).length,
    medianChangePct:quantile(speedups,.5),byId:ids.map((i,k)=>[a.rows[i].id,speedups[k]])};
}
const pairs=[16,64].map(n=>({forward:paired(runs[0],runs[1],n),reverse:paired(runs[3],runs[2],n)}));
console.log(JSON.stringify({trials,deltaPct,off,decode,pairs},null,2));
