// Replay the command printed on the first line of each original log.
// Only the Lab program and its adjacent DX12 DLL are replaced by the rebuild.
const fs = require('node:fs'), assert = require('node:assert/strict');
const {spawn,spawnSync} = require('node:child_process');
const {createHash} = require('node:crypto');
const dir = __dirname+'/';
const lines = path => fs.readFileSync(path,'utf8').trim().split(/\r?\n/);
const digest = path => createHash('sha256').update(fs.readFileSync(path)).digest('hex');
const total = (rows,k) => rows.reduce((s,l)=>s+Number(l.match(new RegExp('\\b'+k+'=([\\d.]+)'))[1]),0);
const round = x => +x.toFixed(4);
const summary = [];
for(const tag of process.argv.slice(2)){
  const [,side,w] = tag.match(/^(cpu|mix)([1248])_\d+$/);
  const standard = side==='cpu', ver = standard?'0097':'0098';
  const hist = '../..'+'/inference-sets/records/'+(standard?'0097-q8-mtp/':'0098-q8-layout/');
  const ref = lines(dir+hist+side+w+'_1.txt');
  const {args,opts,hashes} = JSON.parse(ref[0]);
  const home = 'output/aios-lab-recovered/'+ver+'/output/aios-lab/release/';
  opts.AIOS_QWEN4_EXE = home+'aios-lab.exe';
  for(const [f,h] of Object.entries(hashes)){
    if(f.startsWith('output/aios-lab/release/'))hashes[f]=digest(f.replace('output/aios-lab/release/',home));
    else assert.equal(digest(f),h,f);
  }
  const env = Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
  if(process.env.READ_ONLY!=='1'){
    const fd=fs.openSync(dir+tag+'.txt','wx'), csv=fs.openSync(dir+tag+'.csv','wx');
    fs.writeSync(fd,JSON.stringify({opts,args,hashes})+'\n');
    const smi=spawn('nvidia-smi.exe',['--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu',
      '--format=csv,noheader,nounits','-lms','500'],{stdio:['ignore',csv,csv],windowsHide:true});
    const t=performance.now();
    const r=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd],windowsHide:true});
    smi.kill();fs.closeSync(csv);
    const end={tag,status:r.status,wall:(performance.now()-t)/1000};
    fs.writeSync(fd,JSON.stringify(end)+'\n');fs.closeSync(fd);
    assert.equal(r.status,0,tag);
  }
  const raw=lines(dir+tag+'.txt'), end=JSON.parse(raw.at(-1));
  assert.equal(end.status,0);assert.equal(end.tag,tag);
  assert.deepEqual(JSON.parse(raw[0]),{opts,args,hashes});
  const get=(k,src=raw)=>src.filter(l=>l.startsWith(k+'='));
  const n=+w===1?34:32;
  for(const key of ['request','done']){
    const sig=src=>get(key,src).map(l=>l.replace(/ ttft=.* tokens=/,' '));
    assert.equal(sig(raw).length,n);
    assert.deepEqual(sig(raw),sig(ref),tag+' '+key);
  }
  assert.match(get('dx12_mode')[0],/^dx12_mode=head /);
  assert.match(get('waves')[0],/wfmt=Q8 .*residual=false .*mtp=true kv=fp32 .*joint=true/);
  assert.match(get('hot_k')[0],standard?/^hot_k=39 /:/^hot_k=42 .*compact=true$/);
  const waves=get('wave'), cap=total(get('waves'),'cap');
  assert.equal(waves.length,n/+w);
  assert.equal(get('state_swap').length,standard?0:waves.length);
  assert.equal(get('shared_cpu').length,standard?0:waves.length);
  if(!standard)assert.equal(cap,104);
  for(const key of ['decoded','attempted','accepted'])assert.equal(total(waves,key),total(get('wave',ref),key));
  assert.deepEqual(get('schedule'),get('schedule',ref));
  const seconds=total(waves,'last')-total(waves,'first'),tokens=total(waves,'decoded');
  const ttft=waves.map(l=>total([l],'first')).sort((a,b)=>a-b);
  const row={tag,cap,k:total(get('hot_k'),'hot_k'),requests:n,tokens,seconds:round(seconds),
    rate:round(tokens/seconds),includingFirst:round((tokens+n)/total(waves,'last')),
    firstP95:round(ttft[Math.ceil(.95*ttft.length)-1]),accepted:total(waves,'accepted'),
    misses:total(get('phase'),'gen_miss'),oldMisses:total(get('phase',ref),'gen_miss'),
    shared:total(get('shared_cpu'),'batches'),saves:total(get('state_swap'),'saves')};
  summary.push(row);
  if(process.env.READ_ONLY!=='1')console.log(tag,n,'matched',cap,'slots',row.rate,'token/s');
}
if(process.env.READ_ONLY==='1')console.log(JSON.stringify(summary,null,2));
