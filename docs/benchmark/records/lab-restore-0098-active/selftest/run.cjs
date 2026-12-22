'use strict';
// Fixed regression only. Use the active 0098 build and discard inherited experiment flags.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {spawn,spawnSync}=require('node:child_process'),{createHash}=require('node:crypto');
process.chdir(path.resolve(__dirname,'../../../../..'));
const hist='docs/benchmark/inference-sets/records/0098-q8-layout/';
const exe='output/aios-lab/release/aios-lab.exe';
const hash=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const clean=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.toUpperCase().startsWith('AIOS_')));
const flags=process.argv.slice(2),ids=flags.filter(a=>/^(1|2|4|8|verify)$/.test(a));
const grab=(a,key)=>a.filter(l=>l.startsWith(key+'='));
const n=(l,k)=>Number(l.split(' '+k+'=')[1].split(' ')[0]);
const sum=(a,k)=>a.reduce((v,l)=>v+n(l,k),0);
const config=JSON.parse(fs.readFileSync(__dirname+'/../verified.json','utf8'));
const audit=spawnSync(process.execPath,[__dirname+'/../verify.cjs'],{encoding:'utf8',windowsHide:true});
assert.equal(audit.status,0,audit.stderr);assert.deepEqual(JSON.parse(audit.stdout),config);
for(const id of ids.length?ids:['1','2','4','8','verify']){
  const verify=id==='verify',w=verify?'1':id;
  if(flags.includes('--confirm8'))assert.deepEqual(ids,['8']);
  const tag=flags.includes('--confirm8')?'confirm8':'repeat'+id;
  const source=hist+(verify?'check1_1':'mix'+w+'_1')+'.txt';
  const ref=read(source),previous=read(__dirname+'/../active'+w+'.txt');
  const {args,opts,hashes}=JSON.parse(ref[0]);
  const cmd=verify?args:['tools/qwen4-history.cjs','0098','--workspace','--wave='+w,'--replay'];
  assert.equal(opts.AIOS_QWEN4_EXE,exe);
  assert.equal(opts.AIOS_LAB_Q8_TOGETHER,verify?'verify':'1');
  assert.equal(opts.AIOS_LAB_Q8_SWAP,verify?'verify':'1');
  assert.equal(opts.AIOS_DX_VERIFY,verify?'1':'0');
  if(verify)assert.deepEqual(args,['tools/qwen4-cpu.cjs','--set=docs/benchmark/inference-sets/records/0068-q8-cold/quick.tsv','16','96']);
  for(const [f,h] of Object.entries(hashes)){
    if(f.startsWith('output/aios-lab/release/'))hashes[f]=config.rebuild[path.basename(f)];
    assert.equal(hash(f),hashes[f],f);
  }
  if(!verify){
    const old=JSON.parse(previous[0]);
    for(const [k,val] of Object.entries({cmd,args,opts,hashes}))assert.deepEqual(val,old[k]);
  }
  const log=__dirname+'/'+tag+'.txt';
  if(!flags.includes('--check')){
    const fd=fs.openSync(log,'wx'),csv=fs.openSync(__dirname+'/'+tag+'.csv','wx');
    fs.writeSync(fd,JSON.stringify({tag,cmd,args,opts,hashes,source,start:Date.now()})+'\n');
    const gpu=spawn('nvidia-smi.exe',['--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu',
      '--format=csv,noheader,nounits','-lms','500'],{stdio:['ignore',csv,csv],windowsHide:true});
    const child=spawnSync(process.execPath,cmd,{env:verify?{...clean,...opts}:clean,stdio:['ignore',fd,fd],windowsHide:true});
    gpu.kill();fs.closeSync(csv);
    fs.writeSync(fd,JSON.stringify({tag,status:child.status,end:Date.now()})+'\n');fs.closeSync(fd);
  }
  const ls=read(log),end=JSON.parse(ls.at(-1)),meta=JSON.parse(ls[0]);
  assert.equal(end.status,0,tag);assert.equal(end.tag,tag);
  for(const [k,val] of Object.entries({cmd,args,opts,hashes,source}))assert.deepEqual(meta[k],val);
  assert.match(grab(ls,'waves')[0],/ wfmt=Q8 .* cap=104 residual=false .*mtp=true kv=fp32 .*joint=true/);
  assert.match(grab(ls,'hot_k')[0],/^hot_k=42 .*compact=true/);
  const done=grab(ls,'done'),waves=grab(ls,'wave');
  assert.equal(done.length,verify?4:w==='1'?34:32);assert.equal(waves.length*Number(w),done.length);
  for(const expected of verify?[ref]:[ref,previous,read(hist+'mix'+w+'_2.txt')]){
    for(const k of ['request','done','schedule','state_swap','shared_cpu','q8_stripped']){
      const sig=a=>grab(a,k).map(l=>l.replace(/ ttft=.* tokens=/,' ').replace(/ joint_ms=[\d.]+/,''));
      assert.deepEqual(sig(ls),sig(expected),tag+' '+k);
    }
    for(const [k,keys] of [['wave',['lanes','decoded','attempted','accepted']],['phase',['gen_miss','gen_fuse']]]){
      const sig=a=>grab(a,k).map(l=>keys.map(key=>n(l,key)));
      assert.deepEqual(sig(ls),sig(expected),tag+' '+k);
    }
  }
  if(verify){
    assert.equal(n(grab(ls,'dx12_calls')[0],'checked'),70228480);
    assert.equal(n(grab(ls,'hot_dispatches')[0],'hot_checked'),89687040);
    assert.equal(sum(grab(ls,'state_swap'),'saves'),1080);
    assert.equal(sum(grab(ls,'shared_cpu'),'batches'),490);
    console.log(tag,'DX12 values and CPU checks passed');
  }else{
    const rate=sum(waves,'decoded')/(sum(waves,'last')-sum(waves,'first'));
    console.log(tag,done.length,'requests matched',rate.toFixed(4),'token/s',grab(ls,'requested_slots')[0]);
  }
}
