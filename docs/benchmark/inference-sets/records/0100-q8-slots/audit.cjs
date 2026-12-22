// From the repository root. Throws if any supplied run is incomplete or the
// inputs, token IDs, stop reasons, active flags or measured batch sizes differ.
const fs=require('node:fs'), assert=require('node:assert/strict'), crypto=require('node:crypto');
const read=f=>fs.readFileSync(__dirname+'/'+f,'utf8').trim().split(/\r?\n/);
const rawBase=read('base1_1.txt'), base=JSON.parse(rawBase[0]);
const set=read('../../0100-slots.tsv').slice(1);
assert.deepEqual(set.slice(0,32),read('short.tsv').slice(1));
const sum=a=>a.reduce((a,b)=>a+b,0);
const perc=(a,p=.5)=>a.slice().sort((a,b)=>a-b)[Math.ceil(a.length*p)-1];
const val=(l,k)=>{const m=l.match(new RegExp('\\b'+k+'=([\\d.]+)'));assert(m,k);return +m[1]};
const sig=l=>l.replace(/ ttft=.* tokens=/,' ');
const tags=process.argv.slice(2);
assert(tags.length && new Set(tags).size===tags.length);
const frozen=new Map(read('freeze.sha256').map(line=>{
 const [hash,file]=line.split('  ');
 return [file.replaceAll('\\','/').replace(/^\.\//,''),hash.toLowerCase()];
}));
const groups={}, reference=new Map();
function parse(tag){
 const [,mode,w]=tag.match(/^(base|plan|old|replay)([1248])_\d+$/);
 const historic=['old','replay'].includes(mode);
 const width=+w,n=width===1?34:32,count=n/width;
 const src=historic?read('../0098-q8-layout/base2_1.txt'):rawBase;
 const prompts=historic?read('../0098-q8-layout/short.tsv').slice(1):set;
 const raw=read(tag+'.txt'),header=JSON.parse(raw[0]),end=JSON.parse(raw.at(-1));
 assert.equal(end.tag,tag);assert.equal(end.status,0);
 assert.equal(header.args[0],'tools/qwen4-cpu.cjs');
 assert.equal(header.opts.AIOS_QWEN4_EXE,'output/aios-lab/release/aios-lab.exe');
 for(const f of ['output/aios-lab/release/aios-lab.exe','output/aios-lab/release/aios_dx12.dll']){
   assert.equal(header.hashes[f],frozen.get(f));
 }
 const get=k=>raw.filter(l=>l.startsWith(k+'='));
 const gen=k=>get(k).filter(l=>l.includes(' stage=gen '));
 const q=get('done'),requests=get('request'),waves=get('wave'),phase=get('phase');
 const cores=gen('core'),moes=gen('moe'),schedules=get('schedule');
 const compact=true,k=42,together=true,swap=true,trace=true,limited=false,auto=false;
 const planned=['plan','replay'].includes(mode);
 const old=JSON.parse(read('../0099-q8-tail/base2_1.txt')[0]);
 const plan='docs/benchmark/inference-sets/records/0100-q8-slots/slots.plan';
 assert.deepEqual(header.opts,{...old.opts,AIOS_CPU_WAVE:w,AIOS_Q4_THREADS:width===8?'12':'10',
   AIOS_LAB_COLD_FUSE:width===8?'decode':'0',...(planned?{AIOS_LAB_Q8_LRU_PLAN:plan}:{})});
 assert.equal(get('cpu_limits').length,Number(planned));
 assert.equal(get('q8_lru_slots').length,Number(planned));
 if(planned){
   assert.equal(header.hashes[plan],frozen.get(plan));
   const caps=read('slots.plan')[1].split(' ').map(Number);
   const [allocated,peak]=get('cpu_limits')[0].match(/\[.*?\]/g).map(s=>JSON.parse(s));
   assert.deepEqual(allocated,caps);assert.deepEqual(peak,caps);assert.equal(sum(caps),4160);
 }
 for(const [f,h] of Object.entries(header.hashes)){
   if(f===plan||f.endsWith('short.tsv')||f.endsWith('0100-slots.tsv')||f.endsWith('.cjs')){
     assert.equal(crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex'),h);
   }else assert.equal(h,base.hashes[f]);
 }
 assert.match(get('waves')[0],/wfmt=Q8 .*cap=104 residual=false .*mtp=true kv=fp32 .*vnni=Q16 .*joint=true/);
 assert.match(get('dense_calls')[0],/overlap=true/);
 assert.match(get('mtp_batch')[0],/kv_only=[1-9]\d* verify=false/);
 assert.equal(val(get('hot_k')[0],'hot_k'),k);
 assert.equal(val(get('hot_k')[0],'hot_mib'),k*(compact?127.5:135));
 assert(get('hot_k')[0].endsWith('compact='+compact));
 assert.equal(get('state_swap').length,swap?count:0);
 assert.equal(get('shared_cpu').length,together?count:0);
 for(const a of [waves,phase,cores,moes,schedules])assert.equal(a.length,count);
 assert.deepEqual(requests,src.filter(l=>l.startsWith('request=')).slice(0,n));
 assert.deepEqual(q.map(sig),src.filter(l=>l.startsWith('done=')).slice(0,n).map(sig));
 const steps=get('step_stats'),init=get('wave_init');
 assert.equal(init.length,trace?count:0);
 let ix=0;
 const data=waves.map((l,i)=>{
   const core=cores[i],p=phase[i],moe=moes[i];
   assert.equal(val(schedules[i],'threads'),width===8?12:10);
   assert.equal(val(l,'lanes'),width);assert.equal(val(l,'wave'),i);
   const a=q.slice(i*width,(i+1)*width);
   const delays=Array.from(l.matchAll(/\(([\d.]+), (\d+), (\d+), (\d+)\)/g),m=>m.slice(1).map(Number)).slice(1);
   const n=val(l,'decoded'),seconds=val(l,'last')-val(l,'first');
   assert(Math.abs(sum(delays.map(d=>d[0]))-1000*seconds)<.001);
   assert.equal(val(core,'calls'),delays.length);
   assert.equal(val(core,'rows'),sum(delays.map(d=>d[1]+d[2])));
   assert.equal(val(l,'accepted'),sum(delays.map(d=>d[3])));
   assert.equal(n,sum(a.map(d=>val(d,'output')-1)));
   a.forEach((d,j)=>{
     const id=i*width+j, limit=+prompts[id].split('\t')[3],tokens=JSON.parse(d.split(' tokens=')[1]);
     assert.equal(val(d,'done'),id);assert.equal(val(requests[id],'limit'),limit);
     assert.equal(tokens.length,val(d,'output'));assert.equal(val(d,'input'),JSON.parse(requests[id].split(' ids=')[1]).length);
     assert(d.includes('stop=eos')?[248044,248046].includes(tokens.at(-1)):tokens.length===limit&&d.includes('stop=limit'));
   });
   const miss=val(p,'gen_miss');
   assert.equal(val(moe,'cold')+val(p,'gen_fuse'),miss);
   assert.equal(val(p,'gen_fuse'),width===8?miss:0);
   if(swap)assert.equal(val(get('state_swap')[i],'saves'),val(core,'snapshots'));
   const first=val(l,'first');
   const pre=trace?steps[ix++]:null;
   if(trace){
     assert.equal(val(init[i],'wave_init'),i);
     assert(val(init[i],'init_ms')<=1000*first);
     assert.equal(val(pre,'step_stats'),i);assert.equal(val(pre,'step'),0);
     assert.equal(val(pre,'limit'),0);
     assert(init[i].endsWith('auto_shared='+auto));
     assert(Math.abs(val(pre,'wait_ms')-val(p,'pre_wait'))<.0001);
     assert.equal(val(pre,'save_ns'),val(get('core')[2*i],'save'));
     assert(Math.abs(val(pre,'cold_ms')-val(get('moe')[2*i],'cold_ms'))<.0001);
     assert(Math.abs(val(pre,'hot_ms')-val(p,'pre_hot'))<.0001);
   }
   const rows=delays.map(([ms,active,extra,accepted],j)=>{
     const narrow=width===2 && active===1 && active+extra<=2;
     const row={ms,narrow,tokens:active+accepted,active,extra,accepted};
     if(!trace)return row;
     const s=steps[ix++];
     assert.equal(val(s,'step_stats'),i);assert.equal(val(s,'step'),j+1);
     assert.equal(val(s,'limit'),limited&&narrow?8:0);
     const joint=together&&!(auto&&narrow);
     assert(s.includes(' together='+joint+' '));
     if(!joint)assert.equal(val(s,'batches'),0);
     for(const field of ['batches','mix_ns','in_ns','out_ns','save_ns','rollback_ns','wait_ms','hot_ms','draft_ms','moe_ms','head_ms','hit_ms','cold_ms'])row[field]=val(s,field);
     return row;
   });
   const total=k=>sum(rows.map(r=>r[k]));
   if(trace){
     assert.equal(total('batches'),together?val(get('shared_cpu')[i],'batches'):0);
     for(const [key,parts] of Object.entries({mix:['mix_att','mix_ffn'],in:['lin_in','full_in'],out:['lin_out','full_out'],save:['save'],rollback:['rollback']}))
       assert.equal(total(key+'_ns'),sum(parts.map(name=>val(core,name))));
     for(const key of ['wait','hot','draft','head','moe','hit','cold']){
       const expected=['hit','cold'].includes(key)?val(moe,key+'_ms'):val(p,'gen_'+key);
       assert(Math.abs(total(key+'_ms')-expected)<.001,tag+' '+i+' '+key);
     }
   }
   return {first,seconds,n,rows,miss,preMiss:val(p,'pre_miss'),hits:val(moe,'hits'),genWait:val(p,'gen_wait'),init:trace?val(init[i],'init_ms'):null,
     cold:trace?val(pre,'cold_ms'):null,wait:val(p,'pre_wait'),hot:val(p,'pre_hot')};
 });
 assert.equal(ix,steps.length);
 const key=(historic?'hist':'new')+width;
 const shape=data.map(d=>d.rows.map(r=>[r.active,r.extra,r.accepted]));
 if(reference.has(key))assert.deepEqual(shape,reference.get(key));else reference.set(key,shape);
 const memory=read(tag+'.csv').map(l=>+l.split(',')[2]).filter(Number.isFinite);
 const result={tag,n,wall:end.wall,peak:Math.max(...memory),data,
   completed:q.map(d=>val(d,'total')),eos:q.filter(d=>d.includes('stop=eos')).length};
 (groups[mode+w]??=[]).push(result);
 return result;
}
function summarize(runs){
 const waves=runs.flatMap(r=>r.data),rows=waves.flatMap(d=>d.rows),narrow=rows.filter(r=>r.narrow);
 const total=(k,arr=waves)=>sum(arr.map(x=>x[k]));
 const fixed=v=>Number.isFinite(v)?+v.toFixed(4):null;
 const segment=part=>({
   tokens:total('n',part),miss:total('miss',part),genWait:fixed(total('genWait',part)),
   seconds:fixed(total('seconds',part)),tps:fixed(total('n',part)/total('seconds',part))
 });
 // nanosecond inputs converted to ms in the summary
 const split=arr=>Object.fromEntries(['ms','tokens','batches','mix_ns','in_ns','out_ns','save_ns','rollback_ns','wait_ms','hot_ms','draft_ms','moe_ms','head_ms','hit_ms','cold_ms'].map(k=>[k.replace('_ns','_ms'),fixed(total(k,arr)/(k.endsWith('_ns')?1e6:1))]));
 return {requests:total('n',runs),tokens:total('n'),seconds:fixed(total('seconds')),tps:fixed(total('n')/total('seconds')),
   completed95:fixed(perc(runs.flatMap(r=>r.completed),.95)),eos:total('eos',runs),
   warm95:fixed(perc(runs.flatMap(r=>r.data.slice(1).map(w=>w.first)),.95)),
   p50:fixed(perc(waves.map(w=>w.first))),p95:fixed(perc(waves.map(w=>w.first),.95)),wall:fixed(total('wall',runs)),peak:Math.max(...runs.map(r=>r.peak)),
   first:runs.map(r=>{const {first,init,cold,wait,hot}=r.data[0];return {first,init,cold,wait,hot}}),
   narrow:narrow.length,tail:split(narrow),other:split(rows.filter(r=>!r.narrow)),miss:total('miss'),preMiss:total('preMiss'),hits:total('hits'),hitPct:fixed(100*total('hits')/(total('miss')+total('hits'))),
   genWait:fixed(total('genWait')),preWait:fixed(total('wait')),coldMiB:fixed(total('miss')*3.1875),
   single:runs[0].n===34?{
     short:segment(runs.flatMap(r=>r.data.slice(0,32))),
     long:segment(runs.flatMap(r=>r.data.slice(32)))
   }:undefined,
   perWave:waves.map(w=>[w.preMiss,w.miss,w.genWait,w.seconds])};
}
const all=tags.map(parse);
for(const [mode,runs] of Object.entries(groups)){
  const first=runs[0].data.map(w=>[w.preMiss,w.miss]);
  for(const run of runs.slice(1))assert.deepEqual(run.data.map(w=>[w.preMiss,w.miss]),first,mode);
}
for(const [mode,policy] of [['old2','base'],['replay2','plan']]){
  for(const r of groups[mode]??[])assert.deepEqual(
    r.data.map(w=>[w.preMiss,w.miss]),
    require('./replay.json').test[policy].waves.map(w=>[w.pre,w.gen]));
}
const report={inputs:rawBase.filter(l=>l.startsWith('done=')).map(l=>val(l,'input')),
 runs:Object.fromEntries(all.map(r=>[r.tag,summarize([r])])),
 groups:Object.fromEntries(Object.entries(groups).map(([name,runs])=>[name,summarize(runs)]))};
console.log(JSON.stringify(report,null,2));
