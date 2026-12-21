// Run from the project root. Tags start with gpu, mixed, head or cpu.
const fs=require('fs'),{spawnSync}=require('child_process'),assert=require('assert/strict');
const dir=__dirname+'/', exe='output/35-dx/release/examples/qwen4.exe';
const rows=fs.readFileSync(dir+'../../0060-dx60.tsv','utf8').trimEnd().split(/\r?\n/);
function set(name,count,n) {
 const p=dir+name+'.tsv';
 const data=rows.slice(0,count+1).map((l,i)=>{const a=l.split('\t');if(i)a[3]=String(n);return a.join('\t')}).join('\n')+'\n';
 if(!fs.existsSync(p))fs.writeFileSync(p,data,{flag:'wx'});
 assert.equal(fs.readFileSync(p,'utf8').replace(/\r\n/g,'\n'),data);
 return p;
}
for(const tag of process.argv.slice(2)){
 const mode=tag.split('-')[0],verify=tag.includes('verify'),probe=tag.includes('probe'),long=tag.endsWith('long');
 assert.ok(['gpu','mixed','head','cpu'].includes(mode));
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const opts={AIOS_QWEN4_EXE:exe,AIOS_CPU_WEIGHTS:'q4',AIOS_CPU_JOINT:'1',AIOS_CPU_HEADER:'0',
   AIOS_Q4_MTP:'output/qwen4-mtp-q4-v1',AIOS_Q4_MMAP:'1',AIOS_Q4_THREADS:'8',AIOS_QWEN4_PREFILL:'chunked',
   AIOS_Q4_PRELOAD:'off',AIOS_CPU_WAVE:'1',AIOS_Q4_GPU_HEAD:'0',AIOS_Q4_DX12:mode==='cpu'?'off':mode,AIOS_DX_VERIFY:verify?'1':'0'};
 const file=long?dir+'../0050-accept/long.tsv':verify||probe?set('verify',1,4):set('short',32,16);
 const args=['tools/qwen4-cpu.cjs','--set='+file,'16','256'];
 const fd=fs.openSync(dir+tag+'.txt','wx');
 fs.writeSync(fd,JSON.stringify({opts,args})+'\n');
 const t=performance.now(),r=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd]});
 const done={tag,code:r.status,wall:(performance.now()-t)/1000};
 fs.writeSync(fd,JSON.stringify(done)+'\n');fs.closeSync(fd);console.log(done);
 assert.equal(r.status,0);
 const log=fs.readFileSync(dir+tag+'.txt','utf8');
 assert.equal((log.match(/^done=/gm)||[]).length,verify||probe||long?1:32);
 assert.doesNotMatch(log,/cuda_head|CUDA free/);
 if(mode!=='cpu'){
   assert.match(log,/dx12_device=NVIDIA GeForce RTX 5070/);
   assert.match(log,/dx12_calls=[1-9]/);
   assert.equal(/experts=[1-9]/.test(log),mode==='gpu');
   assert.equal(/checked=[1-9]/.test(log),verify);
 }
}
