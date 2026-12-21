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
const tags=["q8-k42s96-mixed-off1","q8-k42rs96-mixed-recycle1","q8-k42xs96-mixed-quad1","q8-k42rxs96-mixed-both1","q8-k42rxs96-mixed-both2","q8-k42xs96-mixed-quad2","q8-k42rs96-mixed-recycle2","q8-k42s96-mixed-off2"];
assert.deepEqual(runs.map(r=>r.tag),tags);
const raw=require('node:child_process').execFileSync(process.execPath,[__dirname+'/check.cjs',...tags],{encoding:'utf8',maxBuffer:8<<20});
assert.deepEqual(runs,JSON.parse(raw));
for(let j=1;j<=7;j++)assert.deepEqual(JSON.parse(read('round'+j+'.json')),runs.slice(0,j));
const requests=read('mixed.tsv').trim().split(/\r?\n/).slice(1).map(l=>l.split('\t'));
assert.deepEqual([16,128,256].map(n=>requests.filter(a=>+a[3]===n).length),[24,4,4]);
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
  const arm='ACDEEDCA'[i],mode='CE'.includes(arm)?'1':'0';
  assert.deepEqual(meta(r), {...baseline,opts:{...baseline.opts,AIOS_LAB_SKIP_PROMPT_UNDO:mode,AIOS_LAB_RECYCLE_UNDO:'CE'.includes(arm)?'1':'0',AIOS_LAB_LINEAR_QUAD:'DE'.includes(arm)?'1':'0'}});
  assert.deepEqual(r.diff,[]);
  assert.ok(r.timed);assert.equal(r.skip,mode==='1');
  assert.deepEqual(inspect(r),outputs);
  assert.equal(r.rows.length,32);
  for(const key of ['scored','attempted','accepted','routed','gpuVectors','all','gen'])
    assert.equal(r[key],runs[0][key],key);
  for(const [j,row] of r.rows.entries()) {
    for(const key of ['id','gen','limit','gen_layers','pre_layers'])
      assert.equal(row[key],runs[0].rows[j][key],key);
    for(const p of ['pre','gen']){
      const base=runs[0].rows[j],same=base;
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
  return {overall:phases(rows),short:phases(rows.filter(x=>x.limit===16)),cap128:phases(rows.filter(x=>x.limit===128)),cap256:phases(rows.filter(x=>x.limit===256)),long:phases(rows.filter(x=>x.limit>=128)),
    ttftP50:round(quantile(rows.map(x=>x.first),.5)),ttftP95:round(quantile(rows.map(x=>x.first),.95)),
    stepP95ms:round(quantile(gaps,.95)),withInput:round(total('all')/total('sec')),withStartup:round(total('all')/total('wall')),
    cpuPct32:round(100*total('cpu')/(32*total('wall'))),gpuPct:round(sum(util)/util.length),validSamples:util.length,
    wall:avg(rs,'wall'),cpu:avg(rs,'cpu'),maxPeakGiB:Math.max(...rs.map(r=>r.peak)),devicePeakMiB:Math.max(...memory)};
}
const keys=['ple','mix_att','mix_ffn','lin_in','lin_out','prep','state','save','full_in','full_out','kv','rollback'];
const combined={projections:['lin_in','lin_out','full_in','full_out'],mix:['mix_att','mix_ffn'],linear:['lin_in','lin_out','prep','state','save'],full:['full_in','full_out','kv']};
function rowStats(r){
  const log=read(r.tag+'.txt');
  const lengths=Array.from(log.matchAll(/^done=(\d+) input=(\d+)/gm),([,id,len],i)=>{assert.equal(+id,i);return +len});
  const steps=log.split(/\r?\n/).filter(l=>l.startsWith('wave='));
  assert.equal(lengths.length,r.rows.length);
  return r.rows.map((row,i)=>{
    const input=lengths[i],pre=row.pre_core,gen=row.gen_core;
    assert.equal(pre.rows,input-16);
    assert.equal(pre.calls,Math.ceil((pre.rows-1)/5)+1);
    assert.equal(pre.rollback,0);
    const forward=Array.from(steps[i].matchAll(/\(([\d.]+), 1, (\d+), (\d+)\)/g),m=>m.slice(1).map(Number));
    assert.equal(forward.length,1+gen.calls);
    assert.deepEqual(forward[0].slice(1),[0,0]);
    assert.equal(sum(forward.map(([_,extra])=>1+extra))-1,gen.rows);
    const rejected=sum(forward.map(([_,extra,kept])=>extra-kept));
    assert.equal(rejected,gen.rows-row.gen);
    const result={id:row.id,input,limit:row.limit,tokens:row.gen,rejected};
    for(const phase of ['pre','gen']){
      const c=row[phase+'_core'],get=k=>row[phase+'_'+k];
      const ms=Object.fromEntries(keys.map(k=>[k,c[k]/1e6]));
      const total=(phase==='pre'?row.first:row.dt)*1000;
      for(const k of ['moe','head','draft'])ms[k]=get(k);
      const other=total-sum(Object.values(ms));
      assert.ok(other>=-0.001,'overlap '+phase+' '+row.id+' '+other);
      const nested={head_dx:c.head_dx/1e6,coldWait:get('wait'),hotWait:get('hot'),hit:get('hit_ms'),coldCompute:get('cold_ms'),dense:get('dense_ms')};
      assert.ok(nested.head_dx<=ms.head+0.00001);
      assert.ok(sum(Object.entries(nested).filter(([k])=>k!=='head_dx').map(([,v])=>v))<=ms.moe+0.001);
      result[phase]={ms:{...ms,other,total},nested,calls:c.calls,rows:c.rows,snapshots:c.snapshots};
    }
    return result;
  });
}
function breakdown(rows,phase){
  const scale=phase==='pre'?rows.length:sum(rows.map(r=>r.tokens));
  const sub=rows.map(r=>r[phase]);
  const group=k=>Object.fromEntries(Object.keys(sub[0][k]).map(name=>[name,round(sum(sub.map(r=>r[k][name]))/scale)]));
  const ms=group('ms'),nested=group('nested');
  const totals=Object.fromEntries(['calls','rows','snapshots'].map(k=>[k,sum(sub.map(r=>r[k]))]));
  const categories=Object.fromEntries(Object.entries(combined).map(([k,names])=>[k,round(sum(names.map(n=>ms[n])))]));
  const pct=Object.fromEntries(Object.entries({...ms,...categories,...nested}).map(([k,n])=>[k,round(n*100/ms.total)]));
  return {unit:phase==='pre'?'ms/request':'ms/decoded token',scale,totals,ms,nested,categories,pct};
}
const both=rows=>({pre:breakdown(rows,'pre'),gen:breakdown(rows,'gen')});
const steps=r=>read(r.tag+'.txt').split(/\r?\n/).filter(l=>l.startsWith('wave=')).map((line,j)=>{
  const records=Array.from(line.matchAll(/\(([\d.]+), 1, (\d+), (\d+)\)/g),
    ([,time,extra,kept])=>({time:+time,extra:+extra,kept:+kept}));
  const first=records.shift();
  assert.ok(Math.abs(first.time-r.rows[j].first*1000)<0.001);
  assert.ok(Math.abs(records.reduce((n,s)=>n+s.time,0)-1000*r.rows[j].dt)<0.001);
  return records;
});
const shape=trials=>trials.map(steps=>steps.map(s=>[s.extra,s.kept]));
const logs=runs.map(steps);
for(const data of logs)assert.deepEqual(shape(data),shape(logs[0]));
const details=runs.map(rowStats);
for(const [i,trial] of details.entries()){
  for(const [j,row] of trial.entries()){
    const base=details[0][j],r=runs[i];
    for(const k of ['id','input','tokens','limit','rejected'])assert.equal(row[k],base[k]);
    for(const p of ['pre','gen']){
      for(const k of ['calls','rows'])assert.equal(row[p][k],base[p][k]);
      assert.equal(row[p].snapshots,r.skip&&p==='pre'?0:base[p].snapshots);
    }
    assert.ok(base.pre.snapshots>0);
    if(r.recycled){
      const peak=Math.max(...logs[i].slice(0,j+1).flatMap(a=>a.map(s=>s.extra)));
      assert.equal(r.bytes[j],peak*30*128*128*32*4);
    }
  }
}
function analyze(indices,dropFirst=false){
  const chosen=indices.map(i=>runs[i]);
  const sub=indices.flatMap(i=>details[i].filter(r=>!dropFirst||r.id>0));
  const metrics=both(sub);
  const secs=sum(sub.map(r=>r.gen.ms.total))/1000;
  const gen=sum(sub.map(r=>r.tokens));
  const depths={newDepth:[],reuse:[],noDraft:[]};
  for(const i of indices)for(const [id,series] of logs[i].entries()){
    if(dropFirst&&id===0)continue;
    let peak=0;
    for(const step of series){
      depths[step.extra>peak?'newDepth':step.extra?'reuse':'noDraft'].push(step.time);
      peak=Math.max(peak,step.extra);
    }
  }
  const split=Object.fromEntries(Object.entries(depths).map(([k,values])=>[k,{count:values.length,
    ms:round(sum(values)/values.length),p95:round(quantile(values,.95))}]));
  const limitStats=cap=>{
    const select=sub.filter(r=>cap==='long'?r.limit>=128:r.limit===cap);
    const time=sum(select.map(r=>r.gen.ms.total)),tokens=sum(select.map(r=>r.tokens));
    return round(1000*tokens/time);
  };
  const stats={cap16:limitStats(16),cap128:limitStats(128),cap256:limitStats(256),long:limitStats('long'),first:metrics.pre.ms.total,decode:round(gen/secs),
    full:round((gen+sub.length)/(secs+metrics.pre.ms.total*sub.length/1000)),
    save:metrics.gen.ms.save,linear:metrics.gen.ms.lin_in,newDepth:split.newDepth.ms};
  if(dropFirst)return stats;
  const resource=group(chosen);
  assert.ok(Math.abs(resource.overall.decode-stats.decode)<0.00001);
  return {stats,split,metrics,resource,withoutFirst:analyze(indices,true)};
}
const trials=runs.map((r,i)=>({tag:r.tag,...analyze([i])}));
const arms=Object.fromEntries([...'ACDE'].map((a,i)=>[a,analyze([i,7-i])]));
const pct=(a,b)=>round((b/a-1)*100);
const changes=(a,b)=>Object.fromEntries(Object.keys(a).map(k=>[k,pct(a[k],b[k])]));
function compare(base,test){
  const i='ACDE'.indexOf(base),j='ACDE'.indexOf(test);
  const groupStats=(i,id)=>{
    const rows=[runs[i].rows[id],runs[7-i].rows[id]];
    return {first:sum(rows.map(x=>x.first))*500,decode:2*rows[0].gen/sum(rows.map(x=>x.dt)),
      linear:sum(rows.map(x=>x.gen_core.lin_in))/(2e6*rows[0].gen)};
  };
  const byId=requests.map((request,id)=>({id,limit:+request[3],...changes(groupStats(i,id),groupStats(j,id))}));
  const pairs=[[i,j],[7-i,7-j]].map(([a,b])=>changes(trials[a].stats,trials[b].stats));
  const fasterLongBoth=pairs.every(x=>x.cap128>0&&x.cap256>0);
  return {fasterLongBoth,overall:changes(arms[base].stats,arms[test].stats),
    pairs,
    withoutFirst:changes(arms[base].withoutFirst,arms[test].withoutFirst),
    slowerFirst:byId.filter(x=>x.first>0).map(x=>x.id),slowerGen:byId.filter(x=>x.decode<0).map(x=>x.id),
    slowerProjection:byId.filter(x=>x.linear>0).map(x=>x.id),byId};
}
const comparisons=Object.fromEntries(['AC','AD','AE','CE','DE'].map(k=>[k,compare(...k)]));
console.log(JSON.stringify({trials,arms,comparisons,outputs},null,2));