'use strict';
// Run at the main repository root, using local models with a separate restored executable.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process'),{createHash}=require('node:crypto');
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const hash=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const old=read('docs/benchmark/inference-sets/records/0098-q8-layout/guard1_3.txt');
const {args,opts,hashes}=JSON.parse(old[0]);
const log=__dirname+'/smoke.txt',rebuild=require('../verified.json').rebuild;
if(process.argv[2]!=='--check'){
  const restored=process.argv[2];
  assert(restored,'Specify a restored 0098 worktree');
  assert.deepEqual(args,['tools/qwen4-cpu.cjs','--set=docs/benchmark/inference-sets/records/0068-q8-cold/quick.tsv','16','96']);
  for(const [name,h] of Object.entries(hashes)){
    if(name.startsWith('output/aios-lab/release/')){
      hashes[name]=rebuild[path.basename(name)];
      assert.equal(hash(path.join(restored,name)),hashes[name],name);
    }else assert.equal(hash(name),h,name);
  }
  opts.AIOS_QWEN4_EXE=path.join(restored,opts.AIOS_QWEN4_EXE);
  const fd=fs.openSync(log,'wx');
  fs.writeSync(fd,JSON.stringify({args,opts,hashes,start:Date.now()})+'\n');
  const clean=Object.fromEntries(Object.entries(process.env).filter(([key])=>!key.toUpperCase().startsWith('AIOS_')));
  const r=spawnSync(process.execPath,args,{env:{...clean,...opts},stdio:['ignore',fd,fd],windowsHide:true});
  fs.writeSync(fd,JSON.stringify({status:r.status,end:Date.now()})+'\n');fs.closeSync(fd);
}
const raw=read(log);
assert.equal(JSON.parse(raw.at(-1)).status,0);
const head=JSON.parse(raw[0]);
assert.deepEqual(head.args,args);
assert.deepEqual({...head.opts,AIOS_QWEN4_EXE:opts.AIOS_QWEN4_EXE},opts);
for(const [f,h] of Object.entries(head.hashes))assert.equal(h,rebuild[path.basename(f)]??hashes[f],f);
assert.equal(raw.filter(l=>l.startsWith('done=')).length,4);
assert(raw.some(l=>/^hot_k=42 .*compact=true/.test(l)));
assert(raw.some(l=>/^waves=1 .*wfmt=Q8 .*cap=104 /.test(l)));
for(const key of ['request','done','schedule','state_swap','shared_cpu']){
  const sig=ls=>ls.filter(l=>l.startsWith(key+'=')).map(l=>l.replace(/ ttft=.* tokens=/,' ').replace(/ joint_ms=[\d.]+/,''));
  assert.deepEqual(sig(raw),sig(old),key);
}
console.log('0098 restored runtime matched 4/4, including shared expert and state-swap checks.');
