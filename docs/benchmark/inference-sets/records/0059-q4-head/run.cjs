// From repo root: node .../run.cjs a8 b12 c12 d8 check g1 g2 e8
const fs=require('node:fs'), {spawnSync}=require('node:child_process'), assert=require('node:assert/strict');
const dir=__dirname+'/', exe='output/35-hybrid/release/examples/qwen4.exe';
const data=fs.readFileSync(dir+'../../0059-head59.tsv','utf8').trim().split('\n');
function set(name,rows){
 const p=dir+name+'.tsv',s=rows.join('\n')+'\n';
 if(!fs.existsSync(p)) fs.writeFileSync(p,s,{flag:'wx'});
 assert.equal(fs.readFileSync(p,'utf8'),s);
 return p;
}
const fixed=data.map((line,i)=>{const fields=line.split('\t');if(i)fields[3]='16';return fields.join('\t')});
const short=set('short',fixed),sample=set('verify',fixed.slice(0,3));
for(const tag of process.argv.slice(2)){
 const check=tag.startsWith('check'),gpu=tag.startsWith('g'),width=tag.endsWith('x4')?'4':'1';
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const opts={AIOS_QWEN4_EXE:exe,AIOS_CPU_WEIGHTS:'q4',AIOS_CPU_JOINT:'1',
    AIOS_Q4_MTP:'output/qwen4-mtp-q4-v1',AIOS_CPU_HEADER:'0',AIOS_Q4_MMAP:'1',AIOS_Q4_THREADS:tag.includes('12')?'12':'8',
    AIOS_QWEN4_PREFILL:'chunked',AIOS_Q4_PRELOAD:'off',AIOS_CPU_WAVE:width,AIOS_Q4_GPU_HEAD:check?'verify':gpu?'1':'0'};
 const long=tag.endsWith('long');
 if(tag.includes('repeat'))opts.AIOS_Q4_PASSES='2';
 const file=long?dir+'../0050-accept/long.tsv':width==='4'?dir+'../../0059-head59.tsv':check?sample:short;
 const args=['tools/qwen4-cpu.cjs','--set='+file,'16','256'];
 const fd=fs.openSync(dir+tag+'.txt','wx');
 fs.writeSync(fd,JSON.stringify({opts,args})+'\n');
 const t=performance.now(),r=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd]});
 const done={tag,code:r.status,wall:(performance.now()-t)/1000};
 fs.writeSync(fd,JSON.stringify(done)+'\n');fs.closeSync(fd);console.log(done);
 assert.equal(r.status,0);
 const log=fs.readFileSync(dir+tag+'.txt','utf8');
 assert.equal((log.match(/^done=/gm)||[]).length,check||tag.includes('repeat')?2:long?1:32);
 if(gpu||check)assert.match(log,/cuda_head_calls=[1-9]/);
}
