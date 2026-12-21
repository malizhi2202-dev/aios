// b=CPU, h=GPU head, kN=GPU head plus N hot experts/layer, vN=bit audit. p=prefetch, sN=CPU slots. Suffix -r2* or -r3* selects that build, tN sets threads.
const fs=require('node:fs'),{spawnSync}=require('node:child_process'),assert=require('node:assert/strict');
const dir=__dirname+'/', exe='output/35-lab-hot/release/qwen4-lab.exe';
for(const tag of process.argv.slice(2)){
 const [fmt,flags,load,trial]=tag.split('-');
 const v2=trial?.startsWith('r2'),v3=trial?.startsWith('r3');
 const threads=trial?.match(/^r[23]t(6|10|12|16)/)?.[1]??'8';
 const [,policy,slots]=flags.match(/^(b|h|[kv]\d+)p?(?:s(\d+))?$/);
 const k=Number(policy.slice(1)),mode=policy[0]==='v'?'hv':k?'h':policy;
 const width=({two:2,four:4,eight:8}[load]??1), count={train:32,quick:4,short:32,two:32,four:32,eight:32,reply:2,long:1}[load];
 assert.ok(fmt==='q8' && count && ['b','h','hv','hp'].includes(mode));
 const file=dir+({train:'../0063-lab-q8/short.tsv',quick:'quick.tsv',long:'../0050-accept/long.tsv',reply:'../0062-cpu-transfer/reply.tsv'}[load] || 'short.tsv');
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const opts={AIOS_QWEN4_EXE:v3?exe.replace('35-lab-hot/','35-lab-hot3/'):v2?exe.replace('35-lab-hot/','35-lab-hot2/'):exe,AIOS_CPU_WEIGHTS:'q8',AIOS_CPU_JOINT:'1',AIOS_CPU_HEADER:load==='long'?'0':'1',
   AIOS_Q4_MTP:'output/qwen4-mtp-q8-v1',AIOS_Q4_THREADS:threads,AIOS_QWEN4_PREFILL:'chunked',
   AIOS_Q4_PRELOAD:'off',AIOS_CPU_WAVE:String(width),AIOS_Q4_GPU_HEAD:'0',AIOS_Q4_DX12:'off',
   AIOS_CPU_RESIDUAL_DIR:'off',AIOS_CPU_Q8_MMAP:'0',AIOS_CPU_VECTOR_TOP:'0',AIOS_LAB_Q8_LOOKAHEAD:flags.includes('p')?'1':'0',
   AIOS_LAB_Q8_DX12:mode==='b'?'off':'head',AIOS_DX_VERIFY:mode==='hv'?'1':'0'};
 if(load==='train')opts.AIOS_LAB_ROUTES_OUT=dir+'routes.tsv';
 if(slots&&+slots>96)opts.AIOS_LAB_Q8_SLOTS=slots;
 if(k){opts.AIOS_LAB_HOT_PROFILE=dir+'routes.tsv';opts.AIOS_LAB_HOT_K=String(k)}
 const args=['tools/qwen4-cpu.cjs','--set='+file,'16',slots&&+slots<=96?slots:'88'];
 const fd=fs.openSync(dir+tag+'.txt','wx');
 fs.writeSync(fd,JSON.stringify({opts,args})+'\n');
 const sample=/^r[23]t/.test(trial)||width>1;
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
   assert.equal(/checked=[1-9]/.test(log),mode==='hv');
 }
 assert.ok(log.includes('wfmt=Q8 threads='+threads+' cap='+(slots||88)+' residual=false'));
 if(k){
    assert.ok(log.includes('hot_k='+k+' '));
    assert.match(log,/hot_vectors=[1-9]/);
    assert.equal(/hot_checked=[1-9]/.test(log),mode==='hv');
 }
}
