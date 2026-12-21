const fs=require('node:fs'),{spawnSync}=require('node:child_process'),assert=require('node:assert/strict');
const dir=__dirname+'/', exe='output/aios-lab/release/aios-lab.exe';
for(const tag of process.argv.slice(2)){
 const [fmt,flags,load,trial]=tag.split('-');
 const threads=['two','four','eight'].includes(load)?'8':'10';
 const [,policy,rows,slots]=flags.match(/^(b|[kv]42)(r?x?)s(96)$/);
 const k=Number(policy.slice(1)),mode=policy[0]==='v'?'hv':k?'h':policy;
 const width=({two:2,four:4,eight:8}[load]??1),count={quick:4,mixed:32,two:32,four:32,eight:32,long:1}[load];
 assert.ok(fmt==='q8' && count && ['b','h','hv','hp'].includes(mode));
 const file=trial==='replay'?dir+'../0081-q8-combined/mixed.tsv':dir+({train:'../0063-lab-q8/short.tsv',quick:'../0068-q8-cold/quick.tsv',long:'../0050-accept/long.tsv',reply:'../0062-cpu-transfer/reply.tsv'}[load] || 'mixed.tsv');
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const opts={AIOS_LAB_PHASE_STATS:"1",AIOS_LAB_HOT_POLL:"0",AIOS_LAB_COLD_FUSE:"0",AIOS_LAB_Q8_DRAFT:"0",AIOS_LAB_MOE_STATS:"1",AIOS_LAB_COLD_ROWS:"0",AIOS_LAB_PAIR_HITS:"0",AIOS_LAB_LAYER_SLOTS:"0",AIOS_QWEN4_EXE:exe,AIOS_CPU_WEIGHTS:'q8',AIOS_CPU_JOINT:'1',AIOS_CPU_HEADER:load==='long'?'0':'1',
   AIOS_Q4_MTP:'output/qwen4-mtp-q8-v1',AIOS_Q4_THREADS:threads,AIOS_QWEN4_PREFILL:'chunked',
   AIOS_Q4_PRELOAD:'off',AIOS_CPU_WAVE:String(width),AIOS_Q4_GPU_HEAD:'0',AIOS_Q4_DX12:'off',
   AIOS_CPU_RESIDUAL_DIR:'off',AIOS_CPU_Q8_MMAP:'0',AIOS_CPU_VECTOR_TOP:'0',AIOS_LAB_Q8_LOOKAHEAD:flags.includes('p')?'1':'0',
   AIOS_LAB_Q8_DX12:mode==='b'?'off':'head',AIOS_DX_VERIFY:mode==='hv'?'1':'0'};
 opts.AIOS_LAB_CORE_STATS='1'; opts.AIOS_LAB_PLE_STATS='1'; opts.AIOS_LAB_SKIP_PROMPT_UNDO=rows.includes('r')?'1':'0';
 opts.AIOS_LAB_RECYCLE_UNDO=rows.includes('r')?'1':'0';
 opts.AIOS_LAB_LINEAR_QUAD=rows.includes('x')?'1':'0';
 if(k){opts.AIOS_LAB_HOT_PROFILE=dir+'../0066-q8-hot/routes.tsv';opts.AIOS_LAB_HOT_K=String(k)}
 opts.AIOS_LAB_COLD_FIRST=trial.startsWith("cold")?"1":"0";
 const args=['tools/qwen4-cpu.cjs','--set='+file,'16',slots&&+slots<=96?slots:'88'];
 const fd=fs.openSync(dir+tag+'.txt','wx');
 fs.writeSync(fd,JSON.stringify({opts,args})+'\n');
 const sample=true;
 const telemetry=sample?fs.openSync(dir+tag+'.csv','wx'):null;
 const monitor=sample?require('node:child_process').spawn('nvidia-smi.exe',['--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu','--format=csv,noheader,nounits','-lms','500'],{windowsHide:true,stdio:['ignore',telemetry,telemetry]}):null;
 let r;
 const t=performance.now();
 try{r=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd]})}
 finally{if(monitor){monitor.kill();fs.closeSync(telemetry)}}
 const done={tag,code:r.status,wall:(performance.now()-t)/1000};
 fs.writeSync(fd,JSON.stringify(done)+'\n');fs.closeSync(fd);console.log(done);
 assert.equal(r.status,0);
 const log=fs.readFileSync(dir+tag+'.txt','utf8');
 assert.equal((log.match(/^done=/gm)||[]).length,count);
 assert.doesNotMatch(log,/cuda_head|CUDA free|cpu_mapped_layers=40/);
 assert.equal(log.includes('dx12_device='),mode!=='b');
 assert.ok(log.includes('waves='+width+' weights=All'));
 if(flags.includes('p'))assert.match(log,/prefetch=[1-9]/);
 if(mode!=='b'){
   assert.match(log,/dx12_mode=head matrices=1 /);
   assert.match(log,/dx12_calls=[1-9]\d* heads=[1-9]\d* experts=0/);
   assert.equal(/^dx12_calls=.* checked=[1-9]/m.test(log),mode==='hv');
 }
 assert.ok(log.includes('wfmt=Q8 threads='+threads+' cap='+(slots||88)+' residual=false'));
 assert.doesNotMatch(log,/^cold_jobs=/m);
 assert.equal(/^dx12_drafts=[1-9]/m.test(log),false);
 if(k){
    assert.ok(log.includes('requested_k='+k));
    const budget=+log.match(/hot_room_mib=(\d+)/)[1];
    const actual=+log.match(/hot_k=(\d+)/)[1];
    assert.equal(actual,k==='auto'?Math.min(45,Math.floor((budget-128)/135)):42);
    assert.ok(actual>0 && 135*actual+128<=budget);
    assert.match(log,/hot_vectors=[1-9]/);
    assert.equal(/hot_checked=[1-9]/.test(log),mode==='hv');
 }
}
