// Parse the original logs directly. Do not infer decoding rate from process duration.
'use strict';
const fs=require('node:fs'),assert=require('node:assert/strict');
const records=__dirname+'/';
const lines=file=>fs.readFileSync(records+file,'utf8').trim().split(/\r?\n/);
const nums=l=>Object.fromEntries([...l.matchAll(/(?:^| )(\w+)=(\d+(?:\.\d+)?)(?= |$)/g)].map(m=>[m[1],Number(m[2])]));
const sum=(a,k)=>a.reduce((s,l)=>s+l[k],0);
const pct=(a,k,p)=>a.map(l=>l[k]).sort((a,b)=>a-b)[Math.ceil(a.length*p)-1];
const fix=x=>+x.toFixed(4);
const host=fs.existsSync(records+'host.csv')?lines('host.csv').slice(1).map(l=>l.split(',').map(Number)):[];
function run(tag){
  const ls=lines(tag+'.txt'), h=JSON.parse(ls[0]),end=JSON.parse(ls.at(-1));
  assert.equal(end.status,0);assert.equal(end.tag,tag);
  const items=k=>ls.filter(l=>l.startsWith(k+'='));
  const rows=k=>items(k).map(nums);
  const width=+h.opts.AIOS_CPU_WAVE,waves=rows('wave'),done=rows('done'),requests=items('request');
  assert.equal(waves.length*width,done.length);assert.equal(requests.length,done.length);
  const on=h.opts.AIOS_LAB_Q8_PLE_PARALLEL==='1';
  assert.deepEqual(items('ple_parallel'),on?['ple_parallel=1 workers=8 heads=16']:[]);
  const w=rows('waves')[0];
  assert.equal(w.cap,100);assert.equal(rows('hot_k')[0].hot_k,39);
  assert.equal(items('schedule').length,waves.length);
  for(const s of items('schedule'))assert(s.includes(width===8?' threads=12 cold=Decode ':' threads=10 cold=Off '));
  assert.match(items('waves')[0],/wfmt=Q8 .*residual=false .*mtp=true kv=fp32 .*joint=true/);
  const stages=stage=>items('ple_split').filter(l=>l.includes(' stage='+stage+' ')).map(nums);
  const gen=stages('gen'),pre=stages('pre'),phase=rows('phase');
  assert.equal(gen.length,waves.length);assert.equal(pre.length,waves.length);
  const prompts=lines(require('node:path').relative(records,h.args[1].slice(6))).slice(1);
  const tsv=prompts.map(l=>l.split('\t'));
  done.forEach((d,i)=>{
    const [batch,id,ws,cap,style,scene]=tsv[i];
    assert.equal(+batch,Math.floor(i/width)); assert.equal(rows('request')[i].limit,+cap);
    assert(d.input>0&&d.input+d.output<=2048&&d.output<=+cap&&d.output>0);
    Object.assign(d,{cap:+cap,style,scene,ws:+ws,cold:+batch===0});
  });
  waves.forEach((v,i)=>{
    assert.equal(v.wave,i);assert.equal(v.lanes,width);
    const rows=done.slice(i*width,(i+1)*width);
    assert.equal(v.decoded,sum(rows,'output')-width);
    v.duration=v.last-v.first;
    v.long=rows.some(r=>r.style==='long');
    for(const a of [gen[i],pre[i]]){assert.equal(a.reads,16*a.positions);assert.equal(a.mapped,0);}
    v.lookup=gen[i].lookup_ns/1e6; v.wait=phase[i].gen_wait;
  });
  const sig=[requests,items('done').map(l=>l.replace(/ ttft=.* tokens=/,' ')),items('schedule'),
    waves.map(v=>[v.decoded,v.scored,v.attempted,v.accepted,v.misses,v.jobs,v.tiles]),
    gen.map(g=>g.reads),pre.map(g=>g.reads),phase.map(p=>[p.gen_miss,p.pre_miss,p.gen_fuse])];
  const pid=nums(ls.find(l=>l.startsWith('preload_ready '))).pid;
  const proc=host.filter(l=>l[0]===pid&&l[1]>=h.start&&l[1]<=end.end);
  const gpu=lines(tag+'.csv').filter(l=>l.split(',').length===5).map(l=>l.split(',').map(Number));
  const max=(a,i)=>a.length?Math.max(...a.map(l=>l[i])):null;
  const resources={elapsed:fix((end.end-h.start)/1e3),gpuMiB:max(gpu,2),maxW:max(gpu,3),maxC:max(gpu,4),
    sampleCount:proc.length,peakWSMiB:proc.length?fix(max(proc,3)/1048576):null,cpuSeconds:max(proc,2)};
  return {waves,done,gen,pre,phase,sig,resources,h};
}
function summary(runs){
  const all=k=>runs.flatMap(l=>l[k]);
  const waves=all('waves'),done=all('done'),gen=all('gen'),pre=all('pre'),phase=all('phase');
  const tokens=sum(waves,'decoded'),rate=w=>fix(sum(w,'decoded')/sum(w,'duration'));
  const stage=arr=>({positions:sum(arr,'positions'),reads:sum(arr,'reads'),slow:sum(arr,'slow'),
    msPerPosition:fix(sum(arr,'lookup_ns')/1e6/sum(arr,'positions')),totalMs:fix(sum(arr,'lookup_ns')/1e6)});
  const latency=d=>d.length?{n:d.length,p50:fix(pct(d,'ttft',.5)),p95:fix(pct(d,'ttft',.95)),
    p95Total:fix(pct(d,'total',.95)),laneTps:fix((sum(d,'output')-d.length)/(sum(d,'total')-sum(d,'ttft')))}:null;
  return {tokens,tps:rate(waves),withoutFirst:rate(waves.filter(l=>l.wave!==0)),
    longWaves:rate(waves.filter(w=>w.long)),otherWaves:rate(waves.filter(w=>!w.long)),
    ...latency(done),gen:stage(gen),pre:stage(pre),genLookup:fix(sum(waves,'lookup')/tokens),
    wait:fix(sum(waves,'wait')/tokens),misses:sum(phase,'gen_miss'),attempted:sum(waves,'attempted'),accepted:sum(waves,'accepted'),
    minInput:Math.min(...done.map(l=>l.input)),maxInput:Math.max(...done.map(l=>l.input)),
    first:latency(done.filter(d=>d.cold)),later:latency(done.filter(d=>!d.cold)),
    styles:Object.fromEntries(['short','medium','long'].map(s=>[s,latency(done.filter(d=>d.style===s))]))};
}
const results={},full=process.argv.includes('--full');
let identity,exe;
for(const width of [1,2,4,8]){
  let control;
  for(const flag of ['base','pool']){
    const arr=[];
    for(const round of [1,2]){
      const tag=flag+width+'_'+round;
      if(!full&&(!fs.existsSync(records+tag+'.txt')||!lines(tag+'.txt').at(-1).includes('"status":0')))continue;
      const data=run(tag);
      control??=data.sig;
      assert.deepEqual(data.sig,control,tag+' input, tokens, stop, routing or counters changed');
      const digest=data.h.hashes['output/aios-lab/release/aios-lab.exe'];
      exe??=digest;assert.equal(exe,digest);
      identity??=data.sig[0];assert.deepEqual(data.sig[0],identity,tag+' inputs');
      arr.push(data);
      const m=summary([data]);
      results[tag]={...m,...data.resources};
      console.log(tag,'t/s',m.tps,'P95',m.p95,'lookup',m.genLookup,'wait',m.wait,'long',m.longWaves,'other',m.otherWaves);
    }
    if(arr.length===2)results[flag+width]=summary(arr);
  }
}
if(full || process.argv.includes('--partial')){
  if(!full)assert.deepEqual(Object.keys(results),['base1_1','base1_2','base1','pool1_1','pool1_2','pool1','base2_1']);
  const out=JSON.stringify(results,null,2)+'\n';
  if(fs.existsSync(records+'results.json'))assert.equal(fs.readFileSync(records+'results.json','utf8'),out);
  else fs.writeFileSync(records+'results.json',out,{flag:'wx'});
}
