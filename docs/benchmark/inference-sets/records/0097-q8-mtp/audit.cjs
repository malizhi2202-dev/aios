// Report only completed runs. Time excludes first-token work unless labelled e2e.
const fs=require('fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const read=f=>fs.readFileSync(__dirname+'/'+f,'utf8').trim().split(/\r?\n/);
const sum=xs=>xs.reduce((a,b)=>a+b,0);
const percentile=(a,p=.5)=>a.slice().sort((a,b)=>a-b)[Math.ceil(a.length*p)-1];
const val=(l,k)=>{const x=l.match(new RegExp('\\b'+k+'=([\\d.]+)'));assert(x,k);return Number(x[1]);};
const sig=l=>l.replace(/ ttft=.* tokens=/,' ');
const expected=read('base1_1.txt'),cfg=JSON.parse(expected[0]);
const sets=read('../../0097-mtp.tsv').slice(1);
assert.deepEqual(sets.slice(0,32),read('short.tsv').slice(1));
const baseline=key=>expected.filter(l=>l.startsWith(key+'='));
const tags=process.argv.slice(2);
assert(tags.length&&new Set(tags).size===tags.length);
const runs={},by={},details={},totals={};
function parse(tag){
 const raw=read(tag+'.txt'),header=JSON.parse(raw[0]),end=JSON.parse(raw.at(-1));
 const [,mode,w]=tag.match(/^([a-z]+)([1248])_\d+$/);
 const width=+w,n=width===1?34:32,b=width===8;
 const framed=header.args[0]==='aios-inference-lab/q8-auto.cjs';
 const mtp=['mtp','mix','cpu','both','live'].includes(mode);
 const ram=['ram','mix','cpu','memgpu','live'].includes(mode);
 const gpu=['gpu','mix','both','memgpu','live'].includes(mode);
 const opts={...cfg.opts,AIOS_CPU_WAVE:w,AIOS_Q4_THREADS:b?'12':'10',AIOS_LAB_COLD_FUSE:b?'decode':'0'};
 if(mtp)opts.AIOS_LAB_MTP_BATCH='1';
 if(ram)opts.AIOS_LAB_Q8_SLOTS='auto';
 if(gpu)opts.AIOS_LAB_Q8_SHARED='1';
 if(framed){
  const entry={AIOS_CPU_WAVE:w,AIOS_LAB_PHASE_STATS:'1',AIOS_LAB_MOE_STATS:'1',AIOS_LAB_CORE_STATS:'1'};
  if(gpu)Object.assign(entry,{AIOS_LAB_HOT_K:'39',AIOS_LAB_Q8_SHARED:'1'});
  assert.deepEqual(header.opts,entry);
 }else assert.deepEqual(header.opts,opts);
 assert.equal(end.status,0);assert.equal(end.tag,tag);
 for(const [f,h] of Object.entries(header.hashes)){
  if(f.endsWith('short.tsv')||f.endsWith('0097-mtp.tsv')||/frames[24]?\.tsv$/.test(f)||f===header.args[0])
    assert.equal(crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex'),h);
  else if(!f.startsWith('output/aios-lab/'))assert.equal(h,cfg.hashes[f]);
 }
 const get=k=>raw.filter(l=>l.startsWith(k+'='));
 const gen=k=>get(k).filter(l=>l.includes(' stage=gen '));
 const waves=get('wave'),phase=get('phase'),core=gen('core'),moe=gen('moe'),done=get('done'),requests=get('request');
 for(const a of [waves,phase,core,moe,get('schedule')])assert.equal(a.length,n/width);
 assert.deepEqual(requests,baseline('request').slice(0,n));assert.deepEqual(done.map(sig),baseline('done').slice(0,n).map(sig));
 assert.equal(get('mtp_batch').length,+mtp);assert.equal(get('shared_slot').length,+gpu);
 assert.equal(get('requested_slots').length,+ram);
 assert.match(get('waves')[0],/wfmt=Q8 .*residual=false prefix=16 .*mtp=true kv=fp32 .*vnni=Q16 .*joint=true/);
 assert.equal(val(get('waves')[0],'waves'),width);
 assert.equal(val(get('hot_k')[0],'hot_k'),39);
 assert.match(get('dense_calls')[0],/overlap=true/);
 const cap=val(get('waves')[0],'cap');
 if(ram){
  assert.equal(val(get('requested_slots')[0],'requested_slots'),cap);
  assert(val(get('requested_slots')[0],'slot_budget')>=cap && cap<=108);
 }else assert.equal(cap,96);
 if(mtp)assert.match(get('mtp_batch')[0],/kv_only=[1-9]\d* verify=false/);
 if(gpu)assert.match(get('shared_slot')[0],/^shared_slot=38 shared_vectors=[1-9]\d* verify=false/);
 const csv=read(tag+'.csv').map(l=>l.split(',').map(Number)).filter(a=>a.length===5&&a[2]>0&&Number.isFinite(a[1]));
 assert(csv.length);
 const slice=waves.map((l,i)=>{
   const schedule=get('schedule')[i];
   assert.equal(val(schedule,'threads'),b?12:10);
   assert.match(schedule,framed?/pinned_threads=false pinned_cold=false/:/pinned_threads=true pinned_cold=true/);
   assert.equal(val(l,'depth'),4);assert.equal(val(l,'lanes'),width);
   const rows=val(core[i],'rows'),steps=val(core[i],'calls');
   const dt=Array.from(l.matchAll(/\(([\d.]+), (\d+), (\d+), (\d+)\)/g),m=>m.slice(1).map(Number)).slice(1);
   assert.equal(dt.length,steps);assert.equal(rows,sum(dt.map(d=>d[1]+d[2])));
   const tokens=val(l,'decoded'),attempted=val(l,'attempted'),accepted=val(l,'accepted');
   assert.equal(attempted,sum(dt.map(d=>d[2])));assert.equal(accepted,sum(dt.map(d=>d[3])));
   const q=done.slice(i*width,(i+1)*width);
   assert.equal(sum(q.map(l=>val(l,'output')-1)),tokens);
   q.forEach((l,j)=>{
     const id=i*width+j,limit=Number(sets[id].split('\t')[3]);
     assert.equal(val(l,'done'),id);assert.equal(val(requests[id],'limit'),limit);
     const ids=JSON.parse(l.split(' tokens=')[1]);
     assert.equal(ids.length,val(l,'output'));
     assert(l.includes('stop=eos')?[248044,248046].includes(ids.at(-1)):ids.length===limit&&l.includes('stop=limit'));
     assert.equal(val(l,'input'),JSON.parse(requests[id].split(' ids=')[1]).length);
   });
   const miss=val(phase[i],'gen_miss'),hit=val(moe[i],'hits');
   assert.equal(val(moe[i],'cold')+val(phase[i],'gen_fuse'),miss);
   return {q,dt:dt.map(d=>d[0]),tokens,rows,steps,attempted,accepted,miss,hit,jobs:8*40*rows-val(l,'decode_shared'),
     scored:val(l,'scored'),preMiss:val(phase[i],'pre_miss'),draft:val(phase[i],'gen_draft'),hot:val(phase[i],'gen_hot'),
     wait:val(phase[i],'gen_wait'),moe:val(phase[i],'gen_moe'),dense:val(moe[i],'dense_ms'),
     seconds:val(l,'last')-val(l,'first'),total:val(l,'last')};
 });
 const result={cap,exe:header.hashes['output/aios-lab/release/aios-lab.exe'],wall:end.wall,
   cpu:val(get('peak_bytes').at(-1),'cpu_ms')/end.wall/320,gpu:sum(csv.map(a=>a[1]))/csv.length,
   rss:Math.max(...get('peak_bytes').map(l=>val(l,'peak_bytes')))/1048576,device:Math.max(...csv.map(a=>a[2])),
   mtp:get('mtp_batch')[0],shared:get('shared_slot')[0]};
 const key=mode+w;
 (by[key]??=[]).push(...slice);
 return {slice,result};
}
function stats(data) {
 const S=k=>sum(data.map(d=>d[k])),q=data.flatMap(d=>d.q),n=S('tokens');
 return {requests:q.length,tokens:n,tps:n/S('seconds'),e2e:(n+q.length)/S('total'),
  input:[Math.min(...q.map(l=>val(l,'input'))),Math.max(...q.map(l=>val(l,'input')))],
  medianMs:1000*percentile(q.map(l=>val(l,'ttft'))),p95Ms:1000*percentile(q.map(l=>val(l,'ttft')),.95),
  gap95:percentile(data.flatMap(d=>d.dt),.95),perLane:percentile(q.map(l=>(val(l,'output')-1)/(val(l,'total')-val(l,'ttft')))),
  offered:S('attempted'),kept:S('accepted'),miss:S('miss'),preMiss:S('preMiss'),hit:S('hit'),jobs:S('jobs'),
  cpuHit:100*S('hit')/(S('hit')+S('miss')),resident:100*(1-S('miss')/S('jobs')),readMiB:S('miss')*3.1875/n,
  ...Object.fromEntries(['draft','hot','wait','moe','dense'].map(k=>[k,S(k)/n]))};
}
for(const tag of tags){
 const {slice,result}=parse(tag);
 runs[tag]={...result,...stats(slice)};
 const width=tag.match(/\d/)[0],before=details['base'+width];
 const score=a=>a.map(({scored,rows,steps,attempted,accepted,jobs})=>[scored,rows,steps,attempted,accepted,jobs]);
 if(before)assert.deepEqual(score(slice),before,'changed MTP or expert routing counts: '+tag);
 else {assert(tag.startsWith('base'));details['base'+width]=score(slice);}
}
for(const [name,a] of Object.entries(by)){
 totals[name]=stats(a);
 if(name.endsWith('1')) {
  totals[name].short=stats(a.filter((_,i)=>i%34<32)).tps;
  totals[name].long=stats(a.filter((_,i)=>i%34>=32)).tps;
 }
}
console.log(JSON.stringify({runs,totals},(_,v)=>typeof v==='number'?+v.toFixed(5):v,2));
