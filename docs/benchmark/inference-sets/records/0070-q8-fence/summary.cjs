// Aggregate actual elapsed times, never average per-question token rates.
const fs=require('node:fs'), assert=require('node:assert/strict');
const read=f=>fs.readFileSync(__dirname+'/'+f,'utf8');
const runs=JSON.parse(read('round4.json'));
const sum=xs=>xs.reduce((a,b)=>a+b,0);
const round=x=>Number(x.toFixed(4));
const pct=(xs,p)=>xs.slice().sort((a,b)=>a-b)[Math.ceil(p*xs.length)-1];
const get=(l,k)=>Number(l.match(new RegExp('(?:^| )'+k+'=([0-9.]+)'))[1]);
assert.deepEqual(runs.map(r=>r.tag.split('-').at(-1)),['event1','poll1','poll2','event2']);
const {opts:base,args}=JSON.parse(read(runs[0].tag+'.txt').split('\n')[0]);
function group(records,poll){
  const gaps=[],ttft=[],mem=[],dts=[],wall=[],used=[];
  for(const r of records){
    const lines=read(r.tag+'.txt').trim().split(/\r?\n/);
    const c=JSON.parse(lines[0]);
    assert.deepEqual(c.opts,{...base,AIOS_LAB_HOT_POLL:String(poll)});
    assert.deepEqual(c.args,args);
    assert.deepEqual(r.diff,[]);
    for(const k of ['gen','all','misses','attempted','accepted','gpuVectors','routed'])
      assert.equal(r[k],runs[0][k],k);
    const waves=lines.filter(l=>l.startsWith('wave='));
    assert.equal(waves.length,32);
    for(const l of waves){
      const t=get(l,'first');
      ttft.push(t);dts.push(get(l,'last')-t);
      gaps.push(...Array.from(l.matchAll(/\(([\d.]+), \d+, \d+, \d+\)/g),m=>Number(m[1])).slice(1));
    }
    mem.push(...lines.filter(l=>l.startsWith('peak_bytes=')).map(l=>get(l,'peak_bytes')/2**30));
    wall.push(JSON.parse(lines.at(-1)).wall);
    const vram=read(r.tag+'.csv').trim().split(/\r?\n/).map(l=>Number(l.split(',')[2])).filter(v=>v>0 && v<=8192);
    assert.ok(vram.length);
    used.push(Math.max(...vram));
  }
  const total=k=>sum(records.map(r=>r[k]));
  const avg=k=>round(total(k)/records.length);
  return {
    gen:total('gen'),decodeSeconds:round(sum(dts)),decode:round(total('gen')/sum(dts)),
    withInput:round(total('all')/(sum(dts)+sum(ttft))),withStartup:round(total('all')/sum(wall)),
    meanWall:round(sum(wall)/records.length),cpuSeconds:avg('cpu'),moe:avg('moe'),
    gpuWorker:avg('gpuBusy'),gpuWait:avg('gpuWait'),readWait:avg('wait'),
    medianTTFT:round(pct(ttft,.5)),p95TTFT:round(pct(ttft,.95)),p95StepMs:round(pct(gaps,.95)),
    peakGiB:round(Math.max(...mem)),devicePeakMiB:Math.max(...used),
    polls:total('attempts'),early:total('ready'),fallback:total('attempts')-total('ready')
  };
}
const event=group([runs[0],runs[3]],0),poll=group([runs[1],runs[2]],1);
const changes=Object.fromEntries(['decode','withInput','withStartup','cpuSeconds','gpuWorker','gpuWait','readWait','p95StepMs'].map(k=>[k,round(100*(poll[k]/event[k]-1))]));
console.log(JSON.stringify({event,poll,changesPercent:changes},null,2));
