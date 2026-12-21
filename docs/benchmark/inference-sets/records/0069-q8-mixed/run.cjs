const fs=require('node:fs'),{spawnSync}=require('node:child_process'),assert=require('node:assert/strict');
const dir=__dirname+'/', exe='output/35-lab-cold/release/qwen4-lab.exe';
for(const tag of process.argv.slice(2)){
 const [,mode]=tag.match(/^(single|mixed|grouped)-[a-z0-9]+$/);
 const width=mode==='single'?1:8,threads=width===1?'10':'12',fused=width===8;
 const file=dir+(mode==='grouped'?'grouped':'mixed')+'.tsv';
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const opts={AIOS_LAB_COLD_FUSE:fused?"1":"0",AIOS_QWEN4_EXE:exe,AIOS_CPU_WEIGHTS:'q8',AIOS_CPU_JOINT:'1',AIOS_CPU_HEADER:'1',
   AIOS_Q4_MTP:'output/qwen4-mtp-q8-v1',AIOS_Q4_THREADS:threads,AIOS_QWEN4_PREFILL:'chunked',
   AIOS_Q4_PRELOAD:'off',AIOS_CPU_WAVE:String(width),AIOS_Q4_GPU_HEAD:'0',AIOS_Q4_DX12:'off',
   AIOS_CPU_RESIDUAL_DIR:'off',AIOS_CPU_Q8_MMAP:'0',AIOS_CPU_VECTOR_TOP:'0',AIOS_LAB_Q8_LOOKAHEAD:'0',
   AIOS_LAB_Q8_DX12:'head',AIOS_DX_VERIFY:'0'};
 opts.AIOS_LAB_HOT_PROFILE=dir+'../0066-q8-hot/routes.tsv';opts.AIOS_LAB_HOT_K='42';
 const args=['tools/qwen4-cpu.cjs','--set='+file,'16','96'];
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
 assert.equal((log.match(/^done=/gm)||[]).length,32);
 assert.equal((log.match(/^wave=/gm)||[]).length,32/width);
 assert.doesNotMatch(log,/cuda_head|CUDA free|cpu_mapped_layers=40/);
 assert.ok(log.includes('waves='+width+' weights=All wfmt=Q8 threads='+threads+' cap=96 residual=false prefix=16'));
 assert.match(log,/hot_k=42 hot_mib=5670/);
 assert.match(log,/hot_vectors=[1-9]/);
 assert.equal(/^cold_jobs=[1-9]/m.test(log),fused);
}
