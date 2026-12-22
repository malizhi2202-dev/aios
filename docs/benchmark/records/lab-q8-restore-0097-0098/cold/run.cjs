// Fixed historical workload, one cold process at a time. Existing files are protected.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {spawnSync,spawn}=require('node:child_process');
const {createHash}=require('node:crypto');
const root=path.resolve(__dirname,'../../../../..');
process.chdir(root);
const {plan}=require(path.join(root,'tools/qwen4-history-replay.cjs'));
const snap=require('../recovered.json')['0098'];
const digest=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const original='output/aios-lab-recovered/0098',probe='output/aios-lab-q8-cold-audit';
const refDir='docs/benchmark/inference-sets/records/0098-q8-layout/';
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
for(const name of process.argv.slice(2)){
  const [,side,w]=name.match(/^(control|trace|ple)([1248])_[1-9]\d*$/);
  const base=side==='trace'?probe:original;
  const {args,opts}=plan(root,original,'0098',w,['--replay']);
  if(side==='ple')opts.AIOS_LAB_PLE_STATS='1';
  args[0]=path.relative(root,args[0]).replaceAll('\\','/');
  const ref=read(refDir+'mix'+w+'_1.txt');
  const hashes=JSON.parse(ref[0]).hashes;
  for(const [f,h] of Object.entries(snap.artifacts)){
    const file='output/aios-lab/release/'+f;
    hashes[file]=digest(base+'/'+file);
    if(side==='control')assert.equal(hashes[file],h);
  }
  opts.AIOS_QWEN4_EXE=base+'/output/aios-lab/release/aios-lab.exe';
  const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.toUpperCase().startsWith('AIOS_')));
  const stem=path.join(__dirname,name);
  const fd=fs.openSync(stem+'.txt','wx'),gpu=fs.openSync(stem+'.csv','wx');
  fs.writeSync(fd,JSON.stringify({name,start:Date.now(),opts,args,hashes})+'\n');
  const smi=spawn('nvidia-smi.exe',['--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu','--format=csv,noheader,nounits','-lms','500'],{stdio:['ignore',gpu,gpu],windowsHide:true});
  const cp=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd],windowsHide:true});
  smi.kill();fs.closeSync(gpu);
  fs.writeSync(fd,JSON.stringify({name,end:Date.now(),status:cp.status})+'\n');fs.closeSync(fd);
  if(cp.error)throw cp.error;
  assert.equal(cp.status,0,name);
  const raw=read(stem+'.txt');
  const get=(arr,k)=>arr.filter(l=>l.startsWith(k+'='));
  for(const k of ['request','done','schedule','mtp_batch','dx12_calls','state_swap']){
    const sig=arr=>get(arr,k).map(l=>l.replace(/ ttft=.* tokens=/,' '));
    assert.deepEqual(sig(raw),sig(ref),name+' '+k);
  }
  assert.match(get(raw,'waves')[0],/ cap=104 .*mtp=true kv=fp32 /);
  assert.match(get(raw,'hot_k')[0],/^hot_k=42 .*compact=true/);
  const n=w==='1'?34:32;
  assert.equal(get(raw,'done').length,n);
  assert.equal(get(raw,'wave').length,n/+w);
  assert.equal(get(raw,'cold_trace').length,side==='trace'?2*n/+w:0);
  console.log(name,n,'matched');
}
