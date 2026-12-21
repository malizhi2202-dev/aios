// Compare runs only within a precision. Preserve all discrepancies.
const fs=require('node:fs'),assert=require('node:assert/strict');
const dir=__dirname+'/',tags=process.argv.slice(2);
const n=(s,k)=>+s.match(new RegExp('\\b'+k+'=([.\\d]+)'))[1];
const sum=a=>a.reduce((x,y)=>x+y,0), round=x=>+x.toFixed(4);
function pct(a,p){return a.slice().sort((x,y)=>x-y)[Math.floor(p*a.length)]}
function load(tag){
 const lines=fs.readFileSync(dir+tag+'.txt','utf8').trim().split(/\r?\n/),pick=s=>lines.filter(l=>l.startsWith(s));
 const cfg=JSON.parse(lines[0]).opts,end=JSON.parse(lines.at(-1)),head=pick('waves=')[0];
 const name=require('node:path').basename(tag);
 const [fmt,flags,load]=name.split('-');
 assert.equal(end.code,0);assert.equal(end.tag,name);
 assert.match(head,/weights=All .*mtp=true kv=fp32 .*vnni=Q16 depth=auto joint=true/);
 assert.ok(head.includes('wfmt='+(fmt==='q4'?'Q4':'Q8')));
 assert.equal(head.includes('residual=true'),fmt==='mix');
 assert.equal(n(head,'cap'),Number(flags.match(/s(\d+)$/)?.[1]||88));
 assert.equal(n(head,'threads'),+cfg.AIOS_Q4_THREADS);
 assert.equal(n(head,'threads'),['two','four','eight'].includes(load)?8:10);
 assert.equal(cfg.AIOS_QWEN4_EXE,'output/aios-lab/release/aios-lab.exe');
 assert.equal(n(head,'waves'),({two:2,four:4,eight:8}[load]??1));
 assert.equal(n(head,'prefix'),load==='long'?0:16);
 assert.ok(!lines.some(l=>/CUDA free|cuda_head/.test(l)));
 const dx=/^[hkv]/.test(flags),hot=/^[kv]/.test(flags),verify=flags.startsWith('v');
 assert.equal(pick('dx12_device=').length,hot?2:dx?1:0);
 if(dx){
   assert.match(pick('dx12_mode=')[0],/dx12_mode=head matrices=1 /);
   const rec=pick('dx12_calls=')[0];
   assert.ok(n(rec,'heads')>0);
   assert.equal(n(rec,'experts'),0);
   assert.equal(n(pick('dx12_expert_layers=')[0],'dx12_expert_layers'),0);
   const gpuDraft=flags.includes('d'),draft=pick('dx12_drafts=');
   assert.equal(cfg.AIOS_LAB_Q8_DRAFT,gpuDraft?'1':'0');
   assert.equal(draft.length,gpuDraft?1:0);
   let checked=0;
   if(gpuDraft){
     const calls=n(draft[0],'dx12_drafts');
     assert.ok(calls>0);
     assert.equal(calls,sum(pick('wave=').map(l=>n(l,'scored'))));
     assert.equal(n(draft[0],'draft_rows'),40960);
     checked=verify?40960*calls:0;
     assert.equal(n(draft[0],'draft_checked'),checked);
   }
   assert.equal(n(rec,'checked'),verify?248320*n(rec,'heads')+checked:0);
   if(hot){
     const compute=pick('hot_dispatches=')[0],queue=pick('hot_batches=')[0];
     const room=n(pick('hot_room_mib=')[0],'hot_room_mib');
     const requested='42';
     assert.equal(cfg.AIOS_LAB_HOT_K,requested);
     assert.ok(pick('hot_room_mib=')[0].includes('requested_k='+requested));
     const actual=n(pick('hot_k=')[0],'hot_k');
     assert.equal(actual,requested==='auto'?Math.min(45,Math.floor((room-128)/135)):42);
     assert.ok(actual>0&&135*actual+128<=room);
     assert.equal(n(pick('hot_k=')[0],'hot_mib'),135*actual);
     assert.ok(n(queue,'hot_vectors')>0);
     assert.equal(n(compute,'hot_dispatches'),2*n(queue,'hot_batches'));
     assert.equal(n(compute,'hot_checked'),verify?3072*n(queue,'hot_vectors'):0);
   }
 }
 assert.equal(pick('cpu_mapped_layers=40').length,flags.includes('m')?1:0);
 if(flags.includes('m'))assert.equal(n(pick('cpu_mapped_layers=40')[0],'residual_layers'),fmt==='mix'?30:0);
 if (cfg.AIOS_LAB_Q8_LOOKAHEAD!==undefined) {
   assert.equal(cfg.AIOS_LAB_Q8_LOOKAHEAD,String(flags.split('p').length-1));
   assert.equal(cfg.AIOS_CPU_VECTOR_TOP,flags.includes('v')&&!dx?'1':'0');
   assert.equal(cfg.AIOS_CPU_RESIDUAL_DIR,fmt==='mix'?'output/cpu-0037/residual':'off');
   assert.equal(cfg.AIOS_Q4_DX12,fmt==='q4'&&dx?'head':'off');
   assert.equal(cfg.AIOS_LAB_Q8_DX12??'off',fmt!=='q4'&&dx?'head':'off');
 }
 const outputCaps=load==='quick'?[]:fs.readFileSync(dir+(tag.endsWith('-replay')?'../0081-q8-combined/mixed.tsv':'mixed.tsv'),'utf8').trim().split(/\r?\n/).slice(1).map(s=>+s.split('\t')[3]);
 const req=pick('request='),done=pick('done='),waves=pick('wave=');
 assert.equal(done.length,req.length);assert.equal(done.length,n(head,'waves')*waves.length);
 const output=done.map((l,i)=>{
   const ids=JSON.parse(l.split(' tokens=')[1]);
   assert.equal(ids.length,n(l,'output'));assert.equal(n(req[i],'request'),n(l,'done'));
   return [n(l,'done'),l.match(/stop=(\w+)/)[1],ids]
 });
 const gen=sum(waves.map(l=>n(l,'decoded'))),all=sum(done.map(l=>n(l,'output')));
 const sec=sum(waves.map(l=>n(l,'last'))),dt=sec-sum(waves.map(l=>n(l,'first')));
 assert.equal(gen,all-done.length);
 assert.equal(done.length,({train:32,mixed:32,two:32,four:32,eight:32,long:1,reply:2,quick:4}[load]));
 for(const [i,[,stop,ids]] of output.entries()){
   const cap=n(req[i],'limit');
   assert.equal(cap,load==='quick'?16:outputCaps[i]);
   assert.ok(ids.length>0 && ids.length<=cap);
   if(stop==='limit')assert.equal(ids.length,cap);
   else {assert.equal(stop,'eos');assert.ok([248044,248046].includes(ids.at(-1)))}
 }
 const inputs=done.map(l=>n(l,'input')),ttft=done.map(l=>n(l,'ttft')),res=pick('peak_bytes=');
 const gaps=waves.flatMap(l=>Array.from(l.matchAll(/\(([\d.]+), \d+, \d+, \d+\)/g),m=>+m[1]).slice(1));
 const field=k=>sum(waves.map(l=>n(l,k)));
 const early=k=>waves.reduce((a,l)=>a+(l.includes(' '+k+'=')?n(l,k):0),0);
 const cold=pick('cold_jobs='),fused=false;
 assert.equal(cfg.AIOS_LAB_COLD_FUSE,fused?'decode':'0');
 assert.equal(cold.length,fused?1:0);
 const coldN=key=>fused?n(cold[0],key):0;
 if(fused){
    assert.ok(coldN('cold_jobs')>0&&coldN('cold_rows')>=coldN('cold_jobs'));
    assert.ok(coldN('cold_joins')>0&&coldN('cold_compute_ms')>0);
    assert.ok(coldN('cold_jobs')<=field('misses'));
 }
 assert.equal(cfg.AIOS_LAB_HOT_POLL,'0');
 assert.equal(cfg.AIOS_LAB_PHASE_STATS,'1');
 assert.equal(pick('hot_poll_us=').length,0);
 const order=name.split('-')[3].startsWith('cold');assert.equal(cfg.AIOS_LAB_COLD_FIRST,order?'1':'0');
 const overlaps=pick('overlap=');assert.equal(overlaps.length,2*waves.length);
 const phase=pick('phase=');
 assert.equal(phase.length,waves.length);
 assert.equal(cfg.AIOS_LAB_PLE_STATS,'1');
 const splitPle=pick('ple_split=');assert.equal(splitPle.length,2*phase.length);
 const split=pick('moe=');
 assert.equal(split.length,2*phase.length);
 const pairs=pick('hit_pair=');
 assert.equal(pairs.length,split.length);
 const mode='0';
 const recycled=flags.includes('r'),quad=flags.includes('x');
 const pool=pick('recycle='),calls=pick('linear_quad=');
 assert.equal(cfg.AIOS_LAB_RECYCLE_UNDO,recycled?'1':'0');
 assert.equal(cfg.AIOS_LAB_LINEAR_QUAD,quad?'1':'0');
 assert.equal(pool.length,recycled?waves.length:0);
 assert.equal(calls.length,quad?waves.length:0);
 const bytes=pool.map((l,i)=>{
   assert.equal(n(l,'recycle'),i);assert.equal(n(l,'reused'),Number(i>0));
   assert.equal(n(l,'depth'),4);const size=n(l,'rec_bytes');
   assert.ok(size<=240*1024*1024);
   return size;
 });
 if(recycled)assert.ok(Math.max(...bytes)>0);
 const timed=true,skip=recycled||flags.includes('u'),report=pick('core=');
 assert.equal(cfg.AIOS_LAB_LAYER_SLOTS,'0');
 assert.equal(cfg.AIOS_LAB_CORE_STATS,'1');assert.equal(cfg.AIOS_LAB_SKIP_PROMPT_UNDO,skip?'1':'0');
 assert.equal(report.length,timed?waves.length*2:0);
 for(const key of ['cpu_limits=', 'stage_pre=', 'stage_trace_bytes='])assert.equal(pick(key).length,0);
 assert.equal(cfg.AIOS_LAB_STAGE_TRACE,undefined);
 assert.equal(cfg.AIOS_LAB_STAGE_CACHE,undefined);
 assert.equal(cfg.AIOS_LAB_COLD_ROWS,'0');
 assert.equal(cfg.AIOS_LAB_PAIR_HITS,mode);
 assert.equal(cfg.AIOS_LAB_MOE_STATS,'1');
 assert.equal(cfg.AIOS_LAB_Q8_DRAFT,'0');
 const rows=phase.map((l,i)=>{
   const wave=waves[i];
   assert.equal(n(l,'phase'),n(wave,'wave'));
   const parts={};
   for(const key of ['miss','fuse','wait','hot','moe','head','draft']){
     for(const prefix of ['pre','gen']){
       const label=prefix+'_'+key;
       parts[label]=n(l,label);
     }
   }
   for (const [k,p] of ['pre','gen'].entries()) {
     const over=overlaps[2*i+k];
     assert.equal(n(over,'overlap'),n(l,'phase'));assert.ok(over.includes(' stage='+p+' '));
     const win={};
     for(const key of ['groups','hidden','delayed','span_ns','tail_ns'])win[key]=n(over,key);
     assert.ok(win.groups<=parts[p+'_miss']&&win.groups>=Math.ceil(parts[p+'_miss']/12));
     assert.ok(win.hidden<=win.groups&&win.delayed<=win.groups);
     assert.ok(win.tail_ns<=win.span_ns&&win.tail_ns<=parts[p+'_wait']*1e6+20);
     if(p==='pre'||!order)assert.equal(win.delayed,0);
     parts[p+'_window']=win;
     const line=split[2*i+k];
     assert.ok(line.includes(' stage='+p+' '));assert.equal(n(line,'moe'),n(l,'phase'));
     for(const key of ['layers','hits','cold','singles','parallel','checked','dense_ms','hit_ms','cold_ms','single_ms','read_ms'])
       parts[p+'_'+key]=n(line,key);
     assert.equal(n(line,'cold'),parts[p+'_miss']);
     assert.equal(n(line,'parallel'),0);
     assert.equal(n(line,'checked'),0);
     if(timed){
       const entry=report[2*i+k];
       assert.ok(entry.startsWith('core='+n(wave,'wave')+' stage='+p+' '));
       const core={};
       for(const key of ['calls','rows','snapshots','ple','mix_att','mix_ffn','lin_in','lin_out','prep','state','save','full_in','full_out','kv','rollback','head_dx']){
         core[key]=n(entry,key);
         assert.ok(Number.isSafeInteger(core[key])&&core[key]>=0);
         if(!['rollback','save','snapshots'].includes(key))assert.ok(core[key]>0);
       }
       assert.equal(core.calls*40,n(line,'layers'));
       assert.equal(core.snapshots,skip&&p==='pre'?0:30*(core.rows-core.calls));
       assert.equal(core.snapshots>0,core.save>0);
       assert.ok(core.head_dx/1e6<=parts[p+'_head']+0.00001);
       if(p==='gen'){
         assert.equal(core.calls,n(wave,'decoded')-n(wave,'accepted'));
         assert.equal(core.rows,core.calls+n(wave,'attempted'));
       }
       const linePle=splitPle[2*i+k];
       assert.ok(linePle.startsWith('ple_split='+n(wave,'wave')+' stage='+p+' '));
       const ple={};
       for(const key of ['positions','reads','mapped','access_ns','slow','slow_ns','max_ns','lookup_ns','key_ns','value_ns','post_ns']){
         ple[key]=n(linePle,key);
         assert.ok(Number.isSafeInteger(ple[key])&&ple[key]>=0);
       }
       assert.equal(ple.positions,core.rows);
       assert.equal(ple.reads,16*ple.positions);
       assert.equal(ple.mapped,0);
       assert.ok(ple.slow<=ple.reads&&ple.slow_ns>=1e6*ple.slow);
       assert.equal(ple.max_ns>=1e6,ple.slow>0);
       assert.ok(ple.slow_ns<=ple.access_ns&&ple.max_ns<=ple.access_ns);
       assert.ok(ple.access_ns<=ple.lookup_ns);
       ple.overhead_ns=core.ple-ple.lookup_ns-ple.key_ns-ple.value_ns-ple.post_ns;
       assert.ok(ple.overhead_ns>=0);
       parts[p+'_ple']=ple;
       parts[p+'_core']=core;
     }
     const pair=pairs[2*i+k];
     assert.ok(pair.includes(' stage='+p+' '));assert.equal(n(pair,'hit_pair'),n(l,'phase'));
     for (const key of ['small','vectors','paired','verified','small_ms'])parts[p+'_'+key]=n(pair,key);
     assert.ok(n(pair,'small')<=n(line,'hits')&&n(pair,'small_ms')<=n(line,'hit_ms'));
     assert.ok(n(pair,'vectors')>=n(pair,'small')&&n(pair,'vectors')<=8*n(pair,'small'));
     if(p==='pre')assert.equal(n(pair,'small'),0);
     assert.equal(n(pair,'paired'),mode!=='0'?n(pair,'vectors'):0);
     assert.equal(n(pair,'verified'),mode==='verify'?n(pair,'paired'):0);
     assert.ok(n(line,'singles')<=n(line,'cold') && n(line,'single_ms')<=n(line,'cold_ms'));
     const covered=n(line,'dense_ms')+n(line,'hit_ms')+n(line,'cold_ms')+parts[p+'_wait']+parts[p+'_hot'];
     parts[p+'_other_ms']=parts[p+'_moe']-covered;
     assert.ok(parts[p+'_other_ms']>=-0.001);
   }
   assert.equal(parts.pre_fuse,0);
   assert.equal(parts.gen_fuse,fused?parts.gen_miss:0);
   assert.equal(parts.pre_miss+parts.gen_miss,n(wave,'misses'));
   for(const key of ['wait','moe','draft'])
     assert.ok(Math.abs(parts['pre_'+key]+parts['gen_'+key]-n(wave,key+'_ms'))<0.001);
   return {id:n(done[i],'done'),limit:n(req[i],'limit'),first:n(wave,'first'),
     dt:n(wave,'last')-n(wave,'first'),gen:n(wave,'decoded'),...parts};
 });
 assert.equal(sum(rows.map(v=>v.gen_fuse)),coldN('cold_jobs'));
 assert.ok(Math.abs(sum(rows.map(v=>v.pre_hot+v.gen_hot))-n(pick('hot_batches=')[0],'hot_wait_ms'))<0.01);
 if(order)assert.ok(sum(rows.map(r=>r.gen_window.delayed))>0);
 const eligible=sum(rows.map(r=>r.gen_vectors));
 assert.ok(eligible>0);
 if(quad)calls.forEach((l,i)=>{
   assert.equal(n(l,'linear_quad'),i);
   assert.equal(n(l,'calls'),30*(rows[i].pre_core.calls+rows[i].gen_core.calls));
 });
 const metrics={tag,rows,eligible,timed,skip,recycled,quad,bytes,scored:field('scored'),coldJobs:coldN('cold_jobs'),coldRows:coldN('cold_rows'),coldJoins:coldN('cold_joins'),coldCompute:coldN('cold_compute_ms')/1000,coldJoin:coldN('cold_join_ms')/1000,moe:round(field('moe_ms')/1000),k:hot?n(pick("hot_k=")[0],"hot_k"):0,routed:field('jobs')+field('shared'),cap:n(head,'cap'),loadMs:n(head,'load_ms'),gpuVectors:hot?n(pick('hot_batches=')[0],'hot_vectors'):0,
    gpuBusy:hot?n(pick('hot_dispatches=')[0],'hot_busy_ms')/1000:0,gpuWait:hot?n(pick('hot_batches=')[0],'hot_wait_ms')/1000:0,
    issued:early('prefetch'),useful:early('useful'),requests:done.length,inputs:[Math.min(...inputs),Math.max(...inputs)],all,gen,dt:round(dt),sec:round(sec),
    decode:round(gen/dt),full:round(all/sec),first:round(ttft[0]),median:round(pct(ttft,.5)),p95:round(pct(gaps,.95)),wall:round(end.wall),
    peak:round(Math.max(...res.map(l=>n(l,'peak_bytes')))/2**30),faults:n(res.at(-1),'faults'),cpu:n(res.at(-1),'cpu_ms')/1000,
    misses:field('misses'),wait:round(field('wait_ms')/1000),attempted:field('attempted'),accepted:field('accepted')};
 return {req,output,metrics};
}
const group=tags.map(load),base=group[0];
assert.ok(base);
for(const r of group){
 assert.deepEqual(r.req,base.req);
 r.metrics.diff=r.output.flatMap((v,i)=>JSON.stringify(v)===JSON.stringify(base.output[i])?[]:[i]);
}
console.log(JSON.stringify(group.map(r=>r.metrics),null,2));
if(group.some(r=>r.metrics.diff.length))process.exitCode=1;
