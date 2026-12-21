// Read only recorded trial outputs. Wall time includes initialization.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const read = file=>fs.readFileSync(__dirname+'/'+file,'utf8');
const runs = JSON.parse(read('round8.json'));
const sum = values=>values.reduce((a,b)=>a+b,0);
const round = x=>Number(x.toFixed(5));
const avg = (xs,key)=>round(sum(xs.map(x=>x[key]))/xs.length);
const quantile = (xs,p)=>xs.slice().sort((a,b)=>a-b)[Math.ceil(xs.length*p)-1];
const meta = r=>JSON.parse(read(r.tag+'.txt').split('\n')[0]);
const baseline=meta(runs[0]);
const tags=['q8-k42s96-mixed-off1','q8-k42ls96-mixed-layer1','q8-k42ls96-mixed-layer2','q8-k42s96-mixed-off2','q8-k42ls96-mixed-layer3','q8-k42s96-mixed-off3','q8-k42s96-mixed-off4','q8-k42ls96-mixed-layer4'];
assert.deepEqual(runs.map(r=>r.tag),tags);
const raw=require('node:child_process').execFileSync(process.execPath,[__dirname+'/check.cjs',...tags],{encoding:'utf8',maxBuffer:4<<20});
assert.deepEqual(runs,JSON.parse(raw));
for(let j=1;j<=7;j++)assert.deepEqual(JSON.parse(read('round'+j+'.json')),runs.slice(0,j));
const requests=read('mixed.tsv').trim().split(/\r?\n/).slice(1).map(l=>l.split('\t'));
assert.deepEqual([16,32].map(n=>requests.filter(a=>+a[3]===n).length),[24,8]);
function inspect(r){
  const log=read(r.tag+'.txt').split(/\r?\n/);
  const waves=log.filter(l=>l.startsWith('wave='));
  const done=log.filter(l=>l.startsWith('done='));
  const counts=(line,key)=>line.match(new RegExp(' '+key+'=([0-9,]+)'))[1].split(',').map(Number);
  const rows=r.rows.map(({id,limit,gen},j)=>{
    assert.equal(id,+requests[j][1]);
    assert.equal(limit,+requests[j][3]);
    const proposed=counts(waves[j],'proposed'),kept=counts(waves[j],'kept');
    assert.equal(proposed.length,4);assert.equal(kept.length,4);
    kept.forEach((v,i)=>assert.ok(v<=proposed[i]));
    return {id,limit,length:gen+1,stop:done[j].match(/ stop=(\w+)/)[1],proposed,kept};
  });
  assert.equal(sum(rows.flatMap(x=>x.proposed)),r.attempted);
  assert.equal(sum(rows.flatMap(x=>x.kept)),r.accepted);
  return rows;
}
const outputs=inspect(runs[0]);
for (const [i,r] of runs.entries()) {
  const mode=['0','1','1','0','1','0','0','1'][i];
  assert.deepEqual(meta(r), {...baseline,opts:{...baseline.opts,AIOS_LAB_LAYER_SLOTS:mode}});
  assert.deepEqual(r.diff,[]);
  const line=read(r.tag+'.txt').split(/\r?\n/).find(l=>l.startsWith('cpu_limits='));
  if(mode==='1'){
    const limits=JSON.parse(read('plan.json')).slots;
    assert.deepEqual(r.limits,limits);
    assert.deepEqual(JSON.parse(line.split('peak_slots=')[1]),limits);
  }else assert.equal(line,undefined);
  assert.deepEqual(inspect(r),outputs);
  assert.equal(r.rows.length,32);
  for(const key of ['scored','attempted','accepted','routed','gpuVectors','all','gen'])
    assert.equal(r[key],runs[0][key],key);
  for(const [j,row] of r.rows.entries()) {
    for(const key of ['id','gen','limit','gen_layers','pre_layers'])
      assert.equal(row[key],runs[0].rows[j][key],key);
    for(const p of ['pre','gen']){
      const base=runs[0].rows[j],same=runs[mode==='1'?1:0].rows[j];
      assert.equal(row[p+'_hits']+row[p+'_miss'],base[p+'_hits']+base[p+'_miss']);
      assert.equal(row[p+'_miss'],same[p+'_miss']);
    }
    assert.ok(row.pre_hot>=0 && row.gen_hot>=0);
  }
}
function phases(rows) {
  const total = key => sum(rows.map(x=>x[key]));
  const seconds = key=>round(total(key)*1e-3);
  function split(prefix,time) {
    const prefixSum = key=>seconds(prefix+'_'+key);
    const wait=prefixSum('wait'), hot=prefixSum('hot');
    const count=k=>total(prefix+'_'+k);
    const cpu={};
    for(const k of ['dense','hit','cold','single','small','read','other'])cpu[k]=prefixSum(k+'_ms');
    return {cpu,small:count('small'),vectors:count('vectors'),paired:count('paired'),layers:count('layers'),hits:count('hits'),cold:count('cold'),singles:count('singles'),parallel:count('parallel'),seconds:round(time),misses:total(prefix+'_miss'),callbacks:total(prefix+'_fuse'),
      wait,waitPct:round(100*wait/time),hot,hotPct:round(100*hot/time),
      moe:prefixSum('moe'),head:prefixSum('head'),draft:prefixSum('draft')};
  }
  const msPerToken=key=>round(total('gen_'+key)/total('gen'));
  const time=total('dt'),tokens=total('gen');
  return {msPerToken:{overall:round(1000*time/tokens),target20:50,small:msPerToken("small_ms"),hitAndWait:round((total("gen_hit_ms")+total("gen_wait"))/tokens),dense:msPerToken("dense_ms"),hit:msPerToken("hit_ms"),cold:msPerToken("cold_ms"),single:msPerToken("single_ms"),read:msPerToken("read_ms"),other:msPerToken("other_ms"),moe:msPerToken('moe'),coldWait:msPerToken('wait'),hotWait:msPerToken('hot'),head:msPerToken('head'),draft:msPerToken('draft')},
    withInput:round((tokens+rows.length)/(time+total('first'))),requests:rows.length,gen:total('gen'),decode:round(total('gen')/total('dt')),
    first:split('pre',total('first')),generation:split('gen',total('dt'))};
}
function group(rs) {
  const rows=rs.flatMap(r=>r.rows);
  const gaps=[],memory=[],util=[];
  for(const r of rs){
    const log=read(r.tag+'.txt').split(/\r?\n/);
    for(const l of log.filter(l=>l.startsWith('wave='))){
      const times=Array.from(l.matchAll(/\(([\d.]+), \d+, \d+, \d+\)/g),m=>Number(m[1]));
      assert.ok(times.length>0);
      gaps.push(...times.slice(1));
    }
    const telemetry=read(r.tag+'.csv').trim().split(/\r?\n/).map(l=>l.split(','));
    const samples=telemetry.map(a=>Number(a[2])).filter(x=>x>0&&x<=8192);
    util.push(...telemetry.map(a=>Number(a[1])).filter(x=>x>=0&&x<=100));
    assert.ok(samples.length);
    memory.push(Math.max(...samples));
  }
  const total = key=>sum(rs.map(r=>r[key]));
  return {overall:phases(rows),short:phases(rows.filter(x=>x.limit===16)),medium:phases(rows.filter(x=>x.limit===32)),
    ttftP50:round(quantile(rows.map(x=>x.first),.5)),ttftP95:round(quantile(rows.map(x=>x.first),.95)),
    stepP95ms:round(quantile(gaps,.95)),withInput:round(total('all')/total('sec')),withStartup:round(total('all')/total('wall')),
    cpuPct32:round(100*total('cpu')/(32*total('wall'))),gpuPct:round(sum(util)/util.length),validSamples:util.length,
    wall:avg(rs,'wall'),cpu:avg(rs,'cpu'),maxPeakGiB:Math.max(...rs.map(r=>r.peak)),devicePeakMiB:Math.max(...memory)};
}
const off=group([runs[0],runs[3],runs[5],runs[6]]),candidate=group([runs[1],runs[2],runs[4],runs[7]]);
const repeatOff=group([runs[5],runs[6]]),repeatCandidate=group([runs[4],runs[7]]);
const change=(a,b)=>round(100*(b/a-1));
const deltaPct={};
for(const k of ['overall','short','medium'])deltaPct[k]=change(off[k].decode,candidate[k].decode);
for(const k of ['withInput','withStartup','cpu','stepP95ms'])deltaPct[k]=change(off[k],candidate[k]);
const trials=runs.map(r=>({tag:r.tag,decode:r.decode,short:phases(r.rows.filter(x=>x.limit===16)).decode,
  medium:phases(r.rows.filter(x=>x.limit===32)).decode,ms:phases(r.rows).msPerToken,cpu:r.cpu,wall:r.wall}));
// Same request IDs and lengths within each pair. Two paired observations per
// prompt are not independent, so retain each direction rather than pooling wins.
function paired(a,b,limit){
  const ids=a.rows.flatMap((row,i)=>row.limit===limit?[i]:[]);
  const speedups=ids.map(i=>change(b.rows[i].dt,a.rows[i].dt));
  const speed=r=>phases(r.rows.filter(x=>x.limit===limit)).decode;
  return {limit,changePct:change(speed(a),speed(b)),count:ids.length,faster:speedups.filter(v=>v>0).length,
    medianChangePct:quantile(speedups,.5),byId:ids.map((i,k)=>[a.rows[i].id,speedups[k]])};
}
const pairs=[[0,1],[3,2],[5,4],[6,7]].map(([a,b])=>({
  base:runs[a].tag,test:runs[b].tag,
  speedChange:change(phases(runs[a].rows).decode,phases(runs[b].rows).decode),
  byCap:[16,32].map(n=>paired(runs[a],runs[b],n))
}));
const stages=['first','generation'].map(k=>({
  stage:k,missesPct:change(off.overall[k].misses,candidate.overall[k].misses),
  secondsPct:change(off.overall[k].seconds,candidate.overall[k].seconds)
}));
const repeatPct=change(repeatOff.overall.decode,repeatCandidate.overall.decode);
console.log(JSON.stringify({trials,deltaPct,pairs,stages,repeatPct,repeatOff,repeatCandidate,off,candidate},null,2));
