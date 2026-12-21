// Tags: <mode>-<workers>-<lanes>-<expert layers>-<workload>-<trial>
const fs=require('node:fs'),{spawnSync,spawn}=require('node:child_process'),assert=require('node:assert/strict');
const dir=__dirname+'/', exe='output/35-dx2/release/examples/qwen4.exe';
const rows=fs.readFileSync(dir+'../../0061-dx61.tsv','utf8').trimEnd().split(/\r?\n/);
function set(name,count,n) {
 const p=dir+name+'.tsv';
 const data=rows.slice(0,count+1).map((l,i)=>{const a=l.split('\t');if(i)a[3]=String(n);return a.join('\t')}).join('\n')+'\n';
 if(!fs.existsSync(p))fs.writeFileSync(p,data,{flag:'wx'});
 assert.equal(fs.readFileSync(p,'utf8').replace(/\r\n/g,'\n'),data);
 return p;
}
for(const tag of process.argv.slice(2)){
 const [mode,workers,width,layers,work]=tag.split('-');
 const verify=work==='verify', count={long:1,verify:1,tune:8,short:32,orig:32,repro:96}[work];
 assert.ok(count && ['gpu','mixed','head','cpu'].includes(mode) && count%width===0);
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const opts={AIOS_QWEN4_EXE:exe,AIOS_CPU_WEIGHTS:'q4',AIOS_CPU_JOINT:'1',AIOS_CPU_HEADER:'0',
   AIOS_Q4_MTP:'output/qwen4-mtp-q4-v1',AIOS_Q4_MMAP:'1',AIOS_Q4_THREADS:workers,AIOS_QWEN4_PREFILL:'chunked',
   AIOS_Q4_PRELOAD:'off',AIOS_CPU_WAVE:width,AIOS_Q4_GPU_HEAD:'0',AIOS_Q4_DX12:mode==='cpu'?'off':mode,
   AIOS_DX_VERIFY:verify?'1':'0',AIOS_DX_EXPERT_LAYERS:layers};
 if(tag.split('-')[5]?.startsWith('p')) opts.AIOS_CPU_HEADER='1';
 if(work==='repro') Object.assign(opts,{AIOS_Q4_PRELOAD:'q4',AIOS_Q4_PASSES:'3',AIOS_Q4_SAMPLE_WAVES:'4'});
 const file=work==='repro'?dir+'../0053-resident/short.tsv':work==='long'?dir+'../0050-accept/long.tsv':work==='orig'?dir+'../../0061-dx61.tsv':set(work,count,verify?4:16);
 const args=['tools/qwen4-cpu.cjs','--set='+file,'16','256'];
 const fd=fs.openSync(dir+tag+'.txt','wx'), mon=fs.openSync(dir+tag+'.csv','wx');
 const sample=spawn('nvidia-smi',['--query-gpu=timestamp,memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.sm','--format=csv,nounits','--loop-ms=500'],{stdio:['ignore',mon,mon],windowsHide:true});
 fs.writeSync(fd,JSON.stringify({opts,args})+'\n');
 const t=performance.now(),r=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd]});
 const done={tag,code:r.status,wall:(performance.now()-t)/1000};
 sample.kill();fs.closeSync(mon);
 fs.writeSync(fd,JSON.stringify(done)+'\n');fs.closeSync(fd);console.log(done);
 assert.equal(r.status,0);
 const log=fs.readFileSync(dir+tag+'.txt','utf8');
 assert.equal((log.match(/^done=/gm)||[]).length,count);
 assert.doesNotMatch(log,/cuda_head|CUDA free/);
 if(mode!=='cpu'){
   assert.match(log,/dx12_device=NVIDIA GeForce RTX 5070/);
   assert.match(log,/dx12_calls=[1-9]/);
   assert.ok(log.includes('dx12_expert_layers='+layers+'\n') || log.includes('dx12_expert_layers='+layers+'\r\n'));
   assert.equal(/experts=[1-9]/.test(log),mode==='gpu'||+layers>0);
   assert.equal(/checked=[1-9]/.test(log),verify);
 }
}
