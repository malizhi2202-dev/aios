// Serial Q8-only benchmark. h = D3D12 vocabulary projection, hv = bitwise audit.
const fs=require('node:fs'),{spawnSync}=require('node:child_process'),assert=require('node:assert/strict');
const dir=__dirname+'/', exe='output/35-lab-dx/release/qwen4-lab.exe';
for(const tag of process.argv.slice(2)){
 const [fmt,mode,load]=tag.split('-');
 const width=({two:2,four:4,eight:8}[load]??1), count={quick:4,short:32,two:32,four:32,eight:32,reply:2,long:1}[load];
 assert.ok(fmt==='q8' && count && ['b','h','hv','hp'].includes(mode));
 const file=dir+({quick:'../0063-lab-q8/quick.tsv',long:'../0050-accept/long.tsv',reply:'../0062-cpu-transfer/reply.tsv'}[load] || 'short.tsv');
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const opts={AIOS_QWEN4_EXE:exe,AIOS_CPU_WEIGHTS:'q8',AIOS_CPU_JOINT:'1',AIOS_CPU_HEADER:load==='long'?'0':'1',
   AIOS_Q4_MTP:'output/qwen4-mtp-q8-v1',AIOS_Q4_THREADS:'8',AIOS_QWEN4_PREFILL:'chunked',
   AIOS_Q4_PRELOAD:'off',AIOS_CPU_WAVE:String(width),AIOS_Q4_GPU_HEAD:'0',AIOS_Q4_DX12:'off',
   AIOS_CPU_RESIDUAL_DIR:'off',AIOS_CPU_Q8_MMAP:'0',AIOS_CPU_VECTOR_TOP:'0',AIOS_LAB_Q8_LOOKAHEAD:mode==='hp'?'1':'0',
   AIOS_LAB_Q8_DX12:mode==='b'?'off':'head',AIOS_DX_VERIFY:mode==='hv'?'1':'0'};
 const args=['tools/qwen4-cpu.cjs','--set='+file,'16','88'];
 const fd=fs.openSync(dir+tag+'.txt','wx');
 fs.writeSync(fd,JSON.stringify({opts,args})+'\n');
 const t=performance.now(),r=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd]});
 const done={tag,code:r.status,wall:(performance.now()-t)/1000};
 fs.writeSync(fd,JSON.stringify(done)+'\n');fs.closeSync(fd);console.log(done);
 assert.equal(r.status,0);
 const log=fs.readFileSync(dir+tag+'.txt','utf8');
 assert.equal((log.match(/^done=/gm)||[]).length,count);
 assert.doesNotMatch(log,/cuda_head|CUDA free|cpu_mapped_layers=40/);
 assert.equal(log.includes('dx12_device='),mode!=='b');
 assert.ok(log.includes('waves='+width+' weights=All'));
 if(mode==='hp')assert.match(log,/prefetch=[1-9]/);
 if(mode!=='b'){
   assert.match(log,/dx12_mode=head matrices=1 /);
   assert.match(log,/dx12_calls=[1-9]\d* heads=[1-9]\d* experts=0/);
   assert.equal(/checked=[1-9]/.test(log),mode==='hv');
 }
 assert.match(log,/wfmt=Q8 threads=8 cap=88 residual=false/);
}
