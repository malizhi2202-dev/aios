// Isolated engine, 0066 v2 ABI smoke vs archived 0065 CPU. One process at a time.
// b CPU, h GPU vocabulary, e GPU vocabulary + final 10 layers' experts; v = bitwise validation.
const fs=require('node:fs'),{spawnSync}=require('node:child_process'),assert=require('node:assert/strict');
const dir=__dirname+'/',exe='output/35-lab-hot2/release/qwen4-lab.exe';
const tags=process.argv.slice(2);
for(const tag of tags){
 const [fmt,mode,load]=tag.split('-'),q4=fmt==='q4',w=q4?'q4':'q8';
 const width=load==='eight'?8:1,check=mode.includes('v'),gpu=mode!=='b',layers=mode.startsWith('e')?10:0;
 assert.ok((q4||fmt==='mix')&&['b','h','hv','e','ev'].includes(mode)&&['quick','short','eight'].includes(load));
 assert.ok(!layers||q4);
 const file=dir+(load==='quick'?'../0062-cpu-transfer/quick.tsv':'short.tsv');
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const opts={AIOS_QWEN4_EXE:exe,AIOS_CPU_WEIGHTS:w,AIOS_CPU_JOINT:'1',AIOS_CPU_HEADER:'1',
   AIOS_Q4_MTP:'output/qwen4-mtp-'+w+'-v1',AIOS_Q4_THREADS:q4&&width===8?'16':'8',AIOS_QWEN4_PREFILL:'chunked',
   AIOS_Q4_PRELOAD:'off',AIOS_CPU_WAVE:String(width),AIOS_Q4_GPU_HEAD:'0',AIOS_Q4_MMAP:'1',
   AIOS_CPU_RESIDUAL_DIR:q4?'off':'output/cpu-0037/residual',AIOS_CPU_Q8_MMAP:'0',AIOS_CPU_VECTOR_TOP:'0',
   AIOS_LAB_Q8_LOOKAHEAD:'0',AIOS_LAB_Q8_DX12:gpu&&!q4?'head':'off',AIOS_Q4_DX12:gpu&&q4?'head':'off',
   AIOS_DX_VERIFY:check?'1':'0',AIOS_DX_EXPERT_LAYERS:String(layers)};
 if(tag.endsWith('-r3'))opts.AIOS_QWEN4_EXE=exe.replace('35-lab-hot2','35-lab-hot3');
 const args=['tools/qwen4-cpu.cjs','--set='+file,'16',q4?'256':'88'];
 const fd=fs.openSync(dir+tag+'.txt','wx');
 fs.writeSync(fd,JSON.stringify({opts,args})+'\n');
 const t=performance.now(),r=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd]});
 const done={tag,code:r.status,wall:(performance.now()-t)/1000};
 fs.writeSync(fd,JSON.stringify(done)+'\n');fs.closeSync(fd);console.log(done);
 assert.equal(r.status,0);
 const log=fs.readFileSync(dir+tag+'.txt','utf8');
 assert.equal((log.match(/^done=/gm)||[]).length,load==='quick'?4:32);
 assert.doesNotMatch(log,/cuda_head|CUDA free|cpu_mapped_layers=40/);
 assert.equal(log.includes('dx12_device='),gpu);
 assert.ok(log.includes('waves='+width+' weights=All wfmt='+w.toUpperCase()+' threads='+opts.AIOS_Q4_THREADS+' cap='+args.at(-1)+' residual='+!q4));
 if(gpu){
   assert.ok(log.includes('dx12_expert_layers='+layers+'\n')||log.includes('dx12_expert_layers='+layers+'\r'));
   assert.match(log,/dx12_mode=head matrices=1 /);
   assert.match(log,/dx12_calls=[1-9]\d* heads=[1-9]\d* experts=/);
   assert.equal(/checked=[1-9]/.test(log),check);
   assert.equal(/experts=[1-9]/.test(log),layers>0);
 }
 const control='../0065-lab-formats/'+fmt+'-b-'+load;
 if(gpu){
    const trace=str=>str.split(/\r?\n/).filter(l=>/^(request|done)=/.test(l)).map(l=>l.replace(/ ttft=[^ ]+ total=[^ ]+ tokens=/,' tokens='));
    assert.deepEqual(trace(log),trace(fs.readFileSync(dir+control+'.txt','utf8')));
 }
}
