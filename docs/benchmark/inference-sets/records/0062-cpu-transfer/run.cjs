// Run serially at repo root. Tags: format-options-load-trial.
// options m = mapped Q8, v = vector top, d = permissive MTP, b = control.
const fs=require('node:fs'),{spawnSync}=require('node:child_process'),assert=require('node:assert/strict');
const dir=__dirname+'/', exe='output/35-cpu62/release/examples/qwen4.exe';
const rows=fs.readFileSync(dir+'../../0062-transfer62.tsv','utf8').trimEnd().split(/\r?\n/);
function set(name,count,n) {
 const p=dir+name+'.tsv';
 const data=rows.slice(0,count+1).map((l,i)=>{const a=l.split('\t');if(i)a[3]=String(n);return a.join('\t')}).join('\n')+'\n';
 if(!fs.existsSync(p))fs.writeFileSync(p,data,{flag:'wx'});
 assert.equal(fs.readFileSync(p,'utf8').replace(/\r\n/g,'\n'),data);
 return p;
}
for(const tag of process.argv.slice(2)){
 const [fmt,flags,load,trial]=tag.split('-');
 const width=load==='eight'?8:1;
 const count={quick:4,short:32,eight:32,long:1,reply:2}[load];
 assert.ok(count&&['q4','q8','mix'].includes(fmt)&&/^(b|m?v?d?)$/.test(flags));
 const q4=fmt==='q4', w=q4?'q4':'q8';
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const opts={AIOS_QWEN4_EXE:exe,AIOS_CPU_WEIGHTS:w,AIOS_CPU_JOINT:'1',AIOS_CPU_HEADER:load==='long'?'0':'1',
    AIOS_Q4_MTP:'output/qwen4-mtp-'+w+'-v1',AIOS_Q4_MMAP:'1',AIOS_Q4_THREADS:width===8?'16':'8',AIOS_QWEN4_PREFILL:'chunked',
    AIOS_Q4_PRELOAD:'off',AIOS_CPU_WAVE:String(width),AIOS_Q4_GPU_HEAD:'0',AIOS_Q4_DX12:'off',
    AIOS_CPU_RESIDUAL_DIR:fmt==='mix'?'output/cpu-0037/residual':'off',
    AIOS_CPU_Q8_MMAP:flags.includes('m')?'1':'0',AIOS_CPU_VECTOR_TOP:flags.includes('v')?'1':'0',
    AIOS_CPU_MTP_MARGIN:flags.includes('d')?'0':'1.5'};
 const file=load==='long'?dir+'../0050-accept/long.tsv':set(load,count,load==='reply'?128:16);
 const args=['tools/qwen4-cpu.cjs','--set='+file,'16',q4?'256':'88'];
 const fd=fs.openSync(dir+tag+'.txt','wx');
 fs.writeSync(fd,JSON.stringify({opts,args})+'\n');
 const t=performance.now(),r=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd]});
 const done={tag,code:r.status,wall:(performance.now()-t)/1000};
 fs.writeSync(fd,JSON.stringify(done)+'\n');fs.closeSync(fd);console.log(done);
 assert.equal(r.status,0);
 const log=fs.readFileSync(dir+tag+'.txt','utf8');
 assert.equal((log.match(/^done=/gm)||[]).length,count);
 assert.doesNotMatch(log,/cuda_head|CUDA free|dx12_device/);
 assert.equal(log.includes('cpu_mapped_layers=40'),flags.includes('m'));
 assert.ok(log.includes('wfmt='+w.toUpperCase()+' threads='+opts.AIOS_Q4_THREADS+' cap='+args.at(-1)+' residual='+(fmt==='mix')));
}
