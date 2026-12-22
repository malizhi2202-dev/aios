// Run paired workloads from repository root, one child at a time.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto'),{spawnSync,spawn}=require('node:child_process');
const root=path.resolve(__dirname,'../../../../..');
process.chdir(root);
const hash=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const sets='docs/benchmark/inference-sets/',rel='output/aios-lab/release/';
const base='output/aios-lab-0103/',exe=base+rel+'aios-lab.exe';
const clean=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.toUpperCase().startsWith('AIOS_')));
const rows=(arr,k)=>arr.filter(l=>l.startsWith(k+'='));
const sig=(arr,k)=>rows(arr,k).map(l=>l.replace(/ ttft=.* tokens=/,' '));
const tasks=process.argv.slice(2);
if(!tasks.length)for(const w of [1,2,4,8])tasks.push('base'+w+'_1','pool'+w+'_1','pool'+w+'_2','base'+w+'_2');
for(const tag of tasks) {
  const [,mode,w]=tag.match(/^(base|pool|old|new)([1248])_[1-9]\d*$/);
  const fresh=['base','pool'].includes(mode),parallel=['new','pool'].includes(mode);
  const ref=read(sets+'records/0097-q8-mtp/cpu'+w+'_1.txt');
  const {args,opts,hashes}=JSON.parse(ref[0]);
  if(fresh){
    delete hashes[args[1].slice(6)];
    const set=sets+(w==='1'?'0103-q8-read.tsv':'records/0103-q8-read/frames'+w+'.tsv');
    args[1]='--set='+set;hashes[set]=hash(set);
  }
  for(const [file,h] of Object.entries(hashes)){
    if(file.startsWith(rel)) hashes[file]=hash(base+file);
    else assert.equal(hash(file),h,file);
  }
  Object.assign(opts,{AIOS_QWEN4_EXE:exe,AIOS_LAB_Q8_SLOTS:'100',AIOS_LAB_HOT_K:'39',
    AIOS_LAB_PLE_STATS:'1',AIOS_LAB_Q8_PLE_PARALLEL:parallel?'1':'0'});
  const log=__dirname+'/'+tag+'.txt',csv=__dirname+'/'+tag+'.csv';
  if(process.env.READ_ONLY!=='1'){
    const fd=fs.openSync(log,'wx'),gpu=fs.openSync(csv,'wx');
    fs.writeSync(fd,JSON.stringify({tag,args,opts,hashes,start:Date.now()})+'\n');
    const smi=spawn('nvidia-smi.exe',['--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu',
      '--format=csv,noheader,nounits','-lms','500'],{stdio:['ignore',gpu,gpu],windowsHide:true});
    const proc=spawnSync(process.execPath,args,{env:{...clean,...opts},stdio:['ignore',fd,fd],windowsHide:true});
    smi.kill();fs.closeSync(gpu);
    fs.writeSync(fd,JSON.stringify({tag,status:proc.status,end:Date.now()})+'\n');fs.closeSync(fd);
  }
  const lines=read(log),cfg=JSON.parse(lines[0]),end=JSON.parse(lines.at(-1));
  assert.equal(end.status,0,tag);
  assert.deepEqual(cfg.opts,opts);assert.deepEqual(cfg.hashes,hashes);assert.deepEqual(cfg.args,args);
  assert.match(rows(lines,'waves')[0],/ wfmt=Q8 .* cap=100 residual=false .* mtp=true kv=fp32 .* joint=true/);
  assert.match(rows(lines,'hot_k')[0],/^hot_k=39 /);
  assert.equal(rows(lines,'ple_parallel').length,Number(parallel));
  const count=fresh?32:w==='1'?34:32;
  assert.equal(rows(lines,'done').length,count);
  const control=fresh?read(__dirname+'/base'+w+'_1.txt'):ref;
  for(const k of ['request','done','schedule'])assert.deepEqual(sig(lines,k),sig(control,k),tag+' '+k);
  const waves=rows(lines,'wave');
  const sum=k=>waves.reduce((s,l)=>s+Number(l.split(' '+k+'=')[1].split(' ')[0]),0);
  console.log(tag,count,'requests',rows(lines,'requested_slots')[0],(sum('decoded')/(sum('last')-sum('first'))).toFixed(3));
}
