const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync}=require('node:child_process');
const {digest}=require('../../../../../aios-inference-lab/iq3.cjs');
const path='docs/benchmark/inference-sets/',d=__dirname+'/',name=process.argv[2];
assert(['base','mixed','check'].includes(name));
const set=path+'0087-iq3.tsv',answers=require('./answers.json');
const exe='output/aios-lab/release/aios-lab.exe',args=['tools/qwen4-cpu.cjs','--set='+set,'16','96'];
if(name!=='check'){
 const opts={AIOS_QWEN4_EXE:exe,AIOS_CPU_WEIGHTS:'q8',AIOS_CPU_JOINT:'1',AIOS_CPU_HEADER:'1',AIOS_Q4_MTP:'output/qwen4-mtp-q8-v1',AIOS_Q4_THREADS:'10',AIOS_QWEN4_PREFILL:'chunked',AIOS_Q4_PRELOAD:'off',AIOS_CPU_WAVE:'1',AIOS_Q4_GPU_HEAD:'0',AIOS_Q4_DX12:'off',AIOS_CPU_RESIDUAL_DIR:'off',AIOS_CPU_Q8_MMAP:'0',AIOS_CPU_VECTOR_TOP:'0',AIOS_LAB_Q8_DX12:'head',AIOS_LAB_KV:'fp32'};
 if(name==='mixed')opts.AIOS_LAB_IQ3_37='models';
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const files=[exe,set,'models/qwen4-parts/tiktoken.model','output/qwen4-q8-v1/hashes.tsv','output/qwen4-mtp-q8-v1/hashes.tsv'];
 const hashes=Object.fromEntries(files.map(f=>[f,digest(fs.readFileSync(f))]));
 const fd=fs.openSync(d+name+'.txt','wx');fs.writeSync(fd,JSON.stringify({opts,args,hashes})+'\n');
 const r=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd],windowsHide:true});
 fs.writeSync(fd,JSON.stringify({status:r.status})+'\n');fs.closeSync(fd);assert.equal(r.status,0);
}
function read(tag){
 const s=fs.readFileSync(d+tag+'.txt','utf8').trim().split(/\r?\n/);
 assert.equal(JSON.parse(s.at(-1)).status,0);
 assert.equal(s.some(l=>l.includes('GSQ IQ3_XXS routed experts layer=37')),tag==='mixed');
 assert.match(s.find(l=>l.startsWith('waves=')),/waves=1 .*wfmt=Q8 threads=10 cap=96 residual=false prefix=16 .*mtp=true kv=fp32 .*joint=true/);
 const done=s.filter(l=>l.startsWith('done='));
 const output=s.filter(l=>l.startsWith('{"text":')).map(l=>JSON.parse(l).text);
 assert.equal(done.length,32);assert.equal(output.length,32);
 const rows=done.map((l,i)=>{
  assert.equal(+l.match(/^done=(\d+)/)[1],i);
  const ids=JSON.parse(l.split(' tokens=')[1]),stop=l.match(/stop=(\w+)/)[1];
  assert(stop==='limit'?ids.length===16:stop==='eos'&&[248044,248046].includes(ids.at(-1)));
  const text=output[i].replace(/<\|(?:im_end|endoftext)\|>$/,'').trim();
  return {i,text,stop,ids,ok:text===answers[i]};
 });
 console.log(tag,rows.filter(x=>x.ok).length,'of',rows.length);
 return {rows,requests:s.filter(l=>l.startsWith('request=')),hashes:JSON.parse(s[0]).hashes};
}
if(name!=='check'){read(name);process.exit(0)}
const a=read('base'),b=read('mixed');assert.deepEqual(a.requests,b.requests);assert.deepEqual(a.hashes,b.hashes);
assert.equal(a.requests.length,32);
const report=a.rows.map(({i,...base})=>({i,expected:answers[i],base,mixed:b.rows[i],identical:JSON.stringify(base.ids)===JSON.stringify(b.rows[i].ids)&&base.stop===b.rows[i].stop}));
fs.writeFileSync(d+'report.json',JSON.stringify(report,null,2)+'\n');
console.log('identical',report.filter(x=>x.identical).length,'changed',report.filter(x=>!x.identical));

