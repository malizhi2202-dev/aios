// Run only the restored default Lab engine. Run from repository root.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto'),{spawnSync,spawn}=require('node:child_process');
const {plan}=require('../../../../../tools/qwen4-history-replay.cjs');
const snap=require('../recovered.json')['0097'],dir=__dirname+'/';
const hash=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const root=path.resolve(__dirname,'../../../../..');
process.chdir(root);
for(const [file,h] of Object.entries(snap.sources))assert.equal(hash(file),h,file);
for(const f of fs.readdirSync('aios-inference-lab/src',{recursive:true})){
  if(f.endsWith('.rs'))assert(snap.sources['aios-inference-lab/src/'+f.replaceAll('\\','/')],f);
}
const folder='docs/benchmark/inference-sets/records/0097-q8-mtp/';
const exe='output/aios-lab/release/aios-lab.exe',dll='output/aios-lab/release/aios_dx12.dll';
const clean=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.toUpperCase().startsWith('AIOS_')));
const rows=(arr,k)=>arr.filter(l=>l.startsWith(k+'='));
const sig=(arr,k)=>rows(arr,k).map(l=>l.replace(/ ttft=.* tokens=/,' '));
const tags=process.argv.slice(2);
for(const tag of tags){
  const [,mode,w]=tag.match(/^(auto|guard|check|fresh|mixed)([1248])_[1-9]\d*$/);
  const diagnostic=['guard','check'].includes(mode),newSet=['fresh','mixed'].includes(mode);
  const orig=diagnostic?mode+'1_1':'cpu'+w+'_1';
  const hist=read(folder+orig+'.txt');
  const {args,opts,hashes}=JSON.parse(hist[0]);
  if(!diagnostic){
    const selected=plan(root,root,'0097',w,['--replay']);
    assert.deepEqual(selected.opts,opts);
    assert.equal(path.resolve(args[0]),selected.args[0]);
    assert.deepEqual(args.slice(1),selected.args.slice(1));
  }else{
    assert.equal(w,'1');
    assert.deepEqual(args,['tools/qwen4-cpu.cjs','--set=docs/benchmark/inference-sets/records/0068-q8-cold/quick.tsv','16','96']);
    assert.equal(opts.AIOS_QWEN4_EXE,exe);
    assert.equal(opts.AIOS_LAB_MTP_BATCH,'verify');
    assert.equal(opts.AIOS_DX_VERIFY,mode==='check'?'1':'0');
    assert(Object.keys(opts).every(k=>k.startsWith('AIOS_')));
  }
  for(const [file,h] of Object.entries(hashes)){
    if(file===exe||file===dll)hashes[file]=hash(file);
    else assert.equal(hash(file),h,file);
  }
  hashes[args[0]]=hash(args[0]);
  opts.AIOS_QWEN4_EXE=exe;
  if(newSet){
    assert.equal(w,mode==='fresh'?'1':'8');
    const file='docs/benchmark/inference-sets/'+(mode==='fresh'?'0102-replay97.tsv':'records/0102-replay97/mixed.tsv');
    delete hashes[args[1].slice(6)];
    args[1]='--set='+file;hashes[file]=hash(file);
  }
  const log=dir+tag+'.txt',csv=dir+tag+'.csv';
  if(process.env.READ_ONLY!=='1'){
    const fd=fs.openSync(log,'wx'),gpu=fs.openSync(csv,'wx');
    fs.writeSync(fd,JSON.stringify({tag,args,opts,hashes,start:Date.now()})+'\n');
    const smi=spawn('nvidia-smi.exe',['--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu',
      '--format=csv,noheader,nounits','-lms','500'],{stdio:['ignore',gpu,gpu],windowsHide:true});
    const proc=spawnSync(process.execPath,args,{env:{...clean,...opts},stdio:['ignore',fd,fd],windowsHide:true});
    smi.kill();fs.closeSync(gpu);
    fs.writeSync(fd,JSON.stringify({tag,status:proc.status,end:Date.now()})+'\n');fs.closeSync(fd);
    if(proc.error)throw proc.error;
  }
  const raw=read(log),head=JSON.parse(raw[0]),foot=JSON.parse(raw.at(-1));
  assert.equal(foot.status,0,tag);assert.equal(foot.tag,tag);
  assert.deepEqual(head.args,args);assert.deepEqual(head.opts,opts);assert.deepEqual(head.hashes,hashes);
  assert.match(rows(raw,'waves')[0],/ wfmt=Q8 .* residual=false .* mtp=true kv=fp32 .* joint=true/);
  assert.match(rows(raw,'hot_k')[0],/^hot_k=39 /);
  assert.equal(rows(raw,'state_swap').length+rows(raw,'shared_cpu').length,0);
  const count=diagnostic?4:newSet?32:w==='1'?34:32;
  assert.equal(rows(raw,'done').length,count);
  if(mode!=='fresh'){
    const ref=newSet?read(dir+'fresh1_1.txt'):hist;
    for(const k of ['request','done'])assert.deepEqual(sig(raw,k),sig(ref,k),tag+' '+k);
  }
  if(!newSet){
    for(const k of ['schedule','mtp_batch','dx12_calls','shared_slot'])assert.deepEqual(rows(raw,k),rows(hist,k),tag+' '+k);
    const flow=arr=>rows(arr,'wave').map(l=>l.match(/scored=\d+ attempted=\d+ accepted=\d+/)[0]);
    assert.deepEqual(flow(raw),flow(hist));
  }else{
    const target=mode==='mixed'?[1,2,4,8,1,8,4,2,1,1]:Array(32).fill(1);
    assert.deepEqual(rows(raw,'schedule').map(l=>+l.match(/ lanes=(\d+)/)[1]),target);
    for(const l of rows(raw,'schedule'))assert(l.includes(l.includes(' lanes=8 ')?' threads=12 cold=Decode ':' threads=10 cold=Off '));
  }
  const waves=rows(raw,'wave');
  const sum=k=>waves.reduce((s,l)=>s+Number(l.match(new RegExp(' '+k+'=([\\d.]+)'))[1]),0);
  console.log(tag,count,'requests',rows(raw,'requested_slots')[0],(sum('decoded')/(sum('last')-sum('first'))).toFixed(3));
}
