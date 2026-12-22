// Read-only. A width is valid only if all four runs match its archived workload.
const assert = require('node:assert/strict');
const {spec,lines} = require('./run.cjs');
const read = file => lines(__dirname+'/'+file);
const values = (list,key) => list.map(line=>Number(line.match(new RegExp('\\b'+key+'=([\\d.]+)'))[1]));
const sum = a => a.reduce((x,y)=>x+y,0);
const total = (list,k) => sum(values(list,k));
const pct = (a,p) => a.slice().sort((x,y)=>x-y)[Math.ceil(a.length*p)-1];
const rounded = n => +n.toFixed(4);
const signature = l => l.replace(/ ttft=.* tokens=/,' ');
const get = (arr,k) => arr.filter(l=>l.startsWith(k+'='));
const report = {};
function check(tag) {
  const raw=read(tag+'.txt'), {side,old,width,ref,cfg}=spec(tag);
  const end=JSON.parse(raw.at(-1)), n=width===1?34:32, nw=n/width;
  assert.deepEqual(JSON.parse(raw[0]),cfg);
  assert.equal(end.tag,tag); assert.equal(end.status,0);
  const rows=k=>get(raw,k), waves=rows('wave'), phase=rows('phase');
  const done=rows('done'), schedule=rows('schedule');
  for(const key of ['request','done']){
    assert.equal(rows(key).length,n);
    assert.deepEqual(rows(key).map(signature),get(ref,key).map(signature),tag+' '+key);
  }
  for(const arr of [waves,phase,schedule])assert.equal(arr.length,nw);
  assert.match(rows('dx12_mode')[0],/^dx12_mode=head /);
  assert.match(rows('waves')[0],/wfmt=Q8 .*cap=104 residual=false .*mtp=true kv=fp32 .*vnni=Q16 .*joint=true/);
  assert.match(rows('hot_k')[0],width===1?/^hot_k=39 .*compact=false$/:/^hot_k=42 .*compact=true$/);
  assert.match(rows('dense_calls')[0],/overlap=true/);
  assert.match(rows('mtp_batch')[0],/kv_only=[1-9]/);
  const blocked=!old && (width===2 || (width===4 && side!=='fixed'));
  const active=width!==1&&!blocked&&side!=='off';
  assert.equal(rows('q8_stripped').length,blocked?nw:0);
  assert.equal(rows('state_swap').length,active?nw:0);
  assert.equal(rows('shared_cpu').length,active?nw:0);
  assert.equal(rows('cpu_limits').length+rows('q8_lru_slots').length,0);
  const saves=total(rows('state_swap'),'saves'), shared=total(rows('shared_cpu'),'batches');
  assert.equal(saves>0,active);
  assert.equal(shared>0,active&&width!==8);
  if(width===8) assert(total(rows('cold_jobs'),'cold_jobs')>0);
  for(const key of ['accepted','attempted','decoded'])assert.deepEqual(values(waves,key),values(get(ref,'wave'),key));
  assert.deepEqual(values(phase,'gen_miss'),values(get(ref,'phase'),'gen_miss'));
  const perWave=waves.map((l,i)=>{
    assert(schedule[i].includes(width===8?'threads=12 cold=Decode':'threads=10 cold=Off'));
    assert(schedule[i].includes('pinned_threads=true pinned_cold=true'));
    if(blocked)assert.equal(rows('q8_stripped')[i],'q8_stripped='+i+' lanes='+width+' together=off swap=off reason=0101');
    const val=k=>values([l],k)[0], at=k=>values([phase[i]],k)[0];
    assert.equal(val('wave'),i);assert.equal(val('lanes'),width);
    const tokens=val('decoded'),first=val('first'),seconds=val('last')-first;
    const lanes=done.slice(width*i,width*(i+1));
    assert.equal(tokens,total(lanes,'output')-width);
    assert(seconds>=0);
    const intervals=Array.from(l.matchAll(/\(([\d.]+), \d+, \d+, \d+\)/g),m=>+m[1]).slice(1);
    return {tokens,seconds,first,width,miss:at('gen_miss'),wait:at('gen_wait'),moe:at('gen_moe'),
      draft:at('gen_draft'),accepted:val('accepted'),intervals,
      rates:lanes.filter(x=>total([x],'output')>1).map(x=>(total([x],'output')-1)/(total([x],'total')-total([x],'ttft')))};
  });
  const gpu=read(tag+'.csv').map(l=>l.split(',').map(Number)).filter(a=>Number.isFinite(a[1])&&a[2]>0);
  const memory=rows('peak_bytes');
  return {perWave,summary:{tag,requests:n,blocked:rows('q8_stripped').length,saves,shared,wall:end.wall,
    maxMiB:Math.round(Math.max(...values(memory,'peak_bytes'))/1048576),
    cpuPct:rounded(total(memory.slice(-1),'cpu_ms')/(320*end.wall)),
    gpuMiB:gpu.length?Math.max(...gpu.map(a=>a[2])):null,
    gpuPct:gpu.length?rounded(sum(gpu.map(a=>a[1]))/gpu.length):null,...metrics(perWave)}};
}
function metrics(waves){
  const add=k=>sum(waves.map(x=>x[k])), n=add('tokens'), t=add('seconds'), first=waves.map(w=>w.first);
  return {tokens:n,seconds:rounded(t),rate:rounded(n/t),includingFirst:rounded((n+add('width'))/(t+add('first'))),
    laneP50:rounded(pct(waves.flatMap(w=>w.rates),.5)), stepP95:rounded(pct(waves.flatMap(w=>w.intervals),.95)),
    ttftP95:pct(first,.95),ttftP50:pct(first,.5),misses:add('miss'),accepted:add('accepted'),
    waitMs:rounded(add('wait')/n),moeMs:rounded(add('moe')/n),draftMs:rounded(add('draft')/n)};
}
const isolate=process.argv[2]==='isolate';
const repair=process.argv[2]==='repair';
const widths=isolate||repair?[4]:process.argv.length>2?process.argv.slice(2).map(Number):[1,2,4,8];
for(const width of widths){
  assert([1,2,4,8].includes(width));
  const r=report[width]={};
  const [a,b]=isolate?['on','off']:repair?['guard','fixed']:['base','clean'];
  for(const side of [a,b]){
    const pair=[1,2].map(i=>check(side+width+'_'+i));
    const all=pair.flatMap(p=>p.perWave);
    const info=r[side]={runs:pair.map(p=>p.summary),pooled:metrics(all)};
    if(width===1){
      info.short=metrics(pair.flatMap(p=>p.perWave.slice(0,32)));
      info.long=metrics(pair.flatMap(p=>p.perWave.slice(32)));
    }
  }
  r.changePct=rounded((r[b].pooled.rate/r[a].pooled.rate-1)*100);
}
// Same 104-slot single-lane workload, three earlier pairs and two repeats.
// Keep the rounds and their warm/cold mix visible instead of averaging rates.
function history(){
  const result={};
  for(const side of ['base','clean']){
    const paths=[1,2,3].map(i=>'../'+side+'1_'+i).concat([1,2].map(i=>side+'1_'+i));
    const cfg=spec(side+'1_1').cfg;
    const series=paths.map(path=>{
      const data=read(path+'.txt');
      assert.deepEqual(JSON.parse(data[0]),cfg);
      assert.equal(JSON.parse(data.at(-1)).status,0);
      const waves=get(data,'wave'),phase=get(data,'phase');
      assert.equal(waves.length,34);
      const seconds=total(waves,'last')-total(waves,'first'), tokens=total(waves,'decoded');
      assert.equal(tokens,461);
      return {path,tokens,seconds,rate:rounded(tokens/seconds),waitMs:total(phase,'gen_wait')};
    });
    const seconds=sum(series.map(s=>s.seconds)),tokens=sum(series.map(s=>s.tokens));
    result[side]={series,seconds,tokens,rate:rounded(tokens/seconds),waitMs:rounded(sum(series.map(s=>s.waitMs))/tokens)};
  }
  const a=result.base,b=result.clean;
  result.deltaPct=rounded((a.seconds/b.seconds-1)*100);
  result.declines=b.series.filter((v,i)=>v.seconds>a.series[i].seconds).length;
  return result;
}
if(report[1])report[1].fivePairs=history();
if(repair)report[2]={fixed:check('fixed2_1').summary};
console.log(JSON.stringify(report,null,2));
