'use strict';
// Recompute the two workspace replays and the historical mix from raw requests.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const history=path.join(__dirname,'../../../inference-sets/records/0098-q8-layout');
const rows=file=>fs.readFileSync(file,'utf8').trim().split(/\r?\n/);
const numberFields=l=>Object.fromEntries([...l.matchAll(/(?:^| )(\w+)=(\d+(?:\.\d+)?)(?= |$)/g)].map(m=>[m[1],Number(m[2])]));
const sum=(a,k)=>a.reduce((s,x)=>s+x[k],0);
const peak=(a,k)=>Math.max(...a.map(l=>l[k]));
const rounded=x=>+x.toFixed(5);
const quantile=(a,k,q)=>a.map(l=>l[k]).sort((a,b)=>a-b)[Math.ceil(q*a.length)-1];
const speed=waves=>sum(waves,'decoded')/sum(waves,'seconds');
const delta=(a,b)=>rounded(100*(a/b-1));
function parse(file,width) {
  const log=rows(file+'.txt');
  assert.equal(JSON.parse(log.at(-1)).status,0,file);
  const data=key=>log.filter(l=>l.startsWith(key+'=')).map(numberFields);
  const done=data('done'),waves=data('wave'),phase=data('phase'),usage=data('peak_bytes');
  const core=log.filter(l=>l.startsWith('core=')&&l.includes(' stage=gen ')).map(numberFields);
  const gpu=rows(file+'.csv').map(l=>l.split(',').map(Number)).filter(l=>l.length===5&&l.slice(1).every(Number.isFinite));
  assert(gpu.length>0,file);
  assert.equal(done.length,width===1?34:32);
  assert.equal(waves.length*width,done.length);
  assert.equal(core.length,waves.length);
  for (const [i,wave] of waves.entries()) {
    assert.equal(wave.lanes,width);assert.equal(wave.wave,i);
    const batch=done.slice(i*width,(i+1)*width);
    assert.equal(wave.decoded,sum(batch,'output')-width);
    wave.seconds=wave.last-wave.first;assert(wave.seconds>0);
    wave.wait=phase[i].gen_wait;wave.moe=phase[i].gen_moe;
    wave.ple=core[i].ple/1e6;wave.save=core[i].save/1e6;
    wave.miss=phase[i].gen_miss;
    wave.long=width===1&&i>=32;
  }
  return {waves,done,resources:{workingSetMiB:rounded(peak(usage,'peak_bytes')/1048576),
    cpuSeconds:peak(usage,'cpu_ms')/1000,boardMiB:peak(gpu,2),peakW:peak(gpu,3),peakC:peak(gpu,4)},
    swaps:sum(data('state_swap'),'saves'),shared:sum(data('shared_cpu'),'batches')};
}
function compute(...runs) {
  const waves=runs.flatMap(r=>r.waves),done=runs.flatMap(r=>r.done);
  const tokens=sum(waves,'decoded');
  const ms=k=>rounded(sum(waves,k)/tokens);
  const group=long=>waves.filter(w=>w.long===long);
  const ttft=done.filter((_,i)=>i%runs[0].done.length>=waves[0].lanes);
  return {requests:done.length,tokens,tps:rounded(speed(waves)),
    first32:rounded(speed(group(false))),long:group(true).length?rounded(speed(group(true))):null,
    afterInitialBatch:rounded(speed(waves.filter(w=>w.wave!==0))),
    medianFirst:quantile(done,'ttft',.5),p95First:quantile(done,'ttft',.95),
    p95FirstLater:quantile(ttft,'ttft',.95),p95Total:quantile(done,'total',.95),
    initialFirst:waves.filter(w=>w.wave===0).map(w=>w.first),
    meanLaneTps:rounded(tokens/(sum(done,'total')-sum(done,'ttft'))),
    waitMs:ms('wait'),moeMs:ms('moe'),pleMs:ms('ple'),saveMs:ms('save'),
    misses:sum(waves,'miss'),attempted:sum(waves,'attempted'),accepted:sum(waves,'accepted'),
    shared:sum(runs,'shared'),swaps:sum(runs,'swaps'),resources:runs.map(r=>r.resources)};
}
const result={};
const includeConfirm=process.argv.includes('--confirm8');
const arg=process.argv.slice(2).filter(s=>s!=='--confirm8').map(Number);
for(const w of arg.length?arg:[1,2,4,8]){
  const hist=i=>parse(path.join(history,'mix'+w+'_'+i),w);
  const a=parse(path.join(__dirname,'../active'+w),w),b=parse(path.join(__dirname,'repeat'+w),w);
  const original=compute(hist(1),hist(2)),last=compute(a),now=compute(b),combined=compute(a,b);
  for(const key of ['requests','tokens','misses','attempted','accepted','shared','swaps']){
    assert.equal(last[key],now[key],key);assert.equal(combined[key],original[key],key);
  }
  result[w]={original,last,now,combined,vsLast:delta(now.tps,last.tps),vsOriginal:delta(now.tps,original.tps),
    combinedVsOriginal:delta(combined.tps,original.tps)};
  if(includeConfirm && w===8){
    const confirm=parse(path.join(__dirname,'confirm8'),w);
    const solo=compute(confirm);
    for(const key of ['requests','tokens','misses','attempted','accepted','shared','swaps'])assert.equal(solo[key],now[key],key);
    result[w].solo=solo;
    result[w].soloVsRepeat=delta(solo.tps,now.tps);
    result[w].repeatAndSolo=compute(b,confirm);
  }
}
console.log(JSON.stringify(result,null,2));
