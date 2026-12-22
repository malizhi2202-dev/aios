'use strict';
// Exercise the restored workspace with the original mix arguments. No new performance comparison.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto'),{spawnSync,spawn}=require('node:child_process');
const root=path.resolve(__dirname,'../../../..');process.chdir(root);
const lab='docs/benchmark/inference-sets/records/0098-q8-layout/';
const snapshot=require('../lab-q8-restore-0097-0098/recovered.json')['0098'];
const digest=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const lines=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const only=(a,k)=>a.filter(l=>l.startsWith(k+'='));
const field=(l,k)=>Number(l.split(' '+k+'=')[1].split(' ')[0]);
const rate=a=>{
  const waves=only(a,'wave');
  const sum=k=>waves.reduce((s,l)=>s+field(l,k),0);
  return sum('decoded')/(sum('last')-sum('first'));
};
const flags=process.argv.slice(2),check=flags.includes('--check');
const files=lines(lab+'freeze.sha256').filter(l=>!l.includes('\\output\\'));
assert.equal(files.length,33);
for(const entry of files){
  const [sha,file]=entry.split(/\s+/);assert.equal(digest(file),sha.toLowerCase(),file);
}
for(const [file,sha] of Object.entries(snapshot.sources))assert.equal(digest(file),sha,file);
const requested=flags.filter(l=>/^[1248]$/.test(l));
for(const w of requested.length?requested:['1','2','4','8']){
  const ref=lines(lab+'mix'+w+'_1.txt'),tag='active'+w;
  const {opts,args,hashes}=JSON.parse(ref[0]);
  for(const [f,h] of Object.entries(hashes)){
    if(f.startsWith('output/aios-lab/'))hashes[f]=snapshot.artifacts[path.basename(f)];
    else assert.equal(digest(f),h,f);
    assert.equal(digest(f),hashes[f],f);
  }
  const cmd=['tools/qwen4-history.cjs','0098','--workspace','--wave='+w,'--replay'];
  const log=path.join(__dirname,tag+'.txt');
  if(!check){
    const fd=fs.openSync(log,'wx'),csv=fs.openSync(path.join(__dirname,tag+'.csv'),'wx');
    fs.writeSync(fd,JSON.stringify({tag,cmd,args,opts,hashes,start:Date.now()})+'\n');
    const gpu=spawn('nvidia-smi.exe',['--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu',
      '--format=csv,noheader,nounits','-lms','500'],{stdio:['ignore',csv,csv],windowsHide:true});
    const proc=spawnSync(process.execPath,cmd,{stdio:['ignore',fd,fd],windowsHide:true});
    gpu.kill();fs.closeSync(csv);
    fs.writeSync(fd,JSON.stringify({tag,status:proc.status,end:Date.now()})+'\n');fs.closeSync(fd);
  }
  const raw=lines(log),meta=JSON.parse(raw[0]);
  assert.equal(JSON.parse(raw.at(-1)).status,0,tag);
  assert.deepEqual(meta.opts,opts);assert.deepEqual(meta.args,args);assert.deepEqual(meta.hashes,hashes);
  assert.match(only(raw,'hot_k')[0],/^hot_k=42 .*compact=true/);
  assert.match(only(raw,'waves')[0],/ wfmt=Q8 .* cap=104 residual=false .*mtp=true kv=fp32 .*joint=true/);
  const rows=only(raw,'done').length;
  assert.equal(rows,w==='1'?34:32);assert.equal(only(raw,'wave').length*Number(w),rows);
  for(const k of ['request','done','schedule','state_swap','shared_cpu','q8_stripped']){
    const sig=a=>only(a,k).map(l=>l.replace(/ ttft=.* tokens=/,' ').replace(/ joint_ms=[\d.]+/,''));
    assert.deepEqual(sig(raw),sig(ref),tag+' '+k);
  }
  for(const [key,fields] of [['wave',['lanes','decoded','attempted','accepted']],['phase',['gen_miss','gen_fuse']]]){
    const sig=a=>only(a,key).map(l=>fields.map(f=>field(l,f)));
    assert.deepEqual(sig(raw),sig(ref),tag+' '+key);
  }
  const p95=only(raw,'done').map(l=>field(l,'ttft')).sort((a,b)=>a-b)[Math.ceil(rows*.95)-1];
  console.log(tag,rows,'matched',rate(raw).toFixed(3),'token/s',p95.toFixed(3),'P95 s',only(raw,'requested_slots')[0]);
}
