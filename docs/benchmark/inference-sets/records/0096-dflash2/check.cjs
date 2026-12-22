// Recompute all metrics directly from the retained logs.
const fs=require('node:fs'),assert=require('node:assert/strict');
const read=file=>fs.readFileSync(__dirname+'/'+file,'utf8').trim().split(/\r?\n/);
const sum=a=>a.reduce((s,x)=>s+x,0),mean=a=>sum(a)/a.length;
const pct=(a,p)=>a.slice().sort((x,y)=>x-y)[Math.ceil(a.length*p)-1];
function val(line,key){
 const m=line.match(new RegExp('\\b'+key+'=([\\d.]+)')); assert(m,key+' missing');return Number(m[1]);
}
const fields=(a,k)=>a.map(l=>val(l,k));
const tags=process.argv.length>2?process.argv.slice(2):'base2 flash2 base3 flash3 wide1 multi1 multi2 wide2 two1 pair1 quad1 four1 four2 quad2 pair2 two2'.split(' ');
assert.equal(tags[0].replace(/\d+$/,''),'base');
assert.equal(tags.length,new Set(tags).size);
const runs={},changes={},results={},comparisons={};
const original=JSON.parse(read('../0093-q8-experts/base1.txt')[0]);
const sets=read('../../0096-dflash2.tsv').slice(1);
assert.deepEqual(read('short.tsv').slice(1),sets.slice(0,32));
let ref;
function load(tag){
 const raw=read(tag+'.txt'),head=JSON.parse(raw[0]),end=JSON.parse(raw.at(-1));
 const get=k=>raw.filter(l=>l.startsWith(k+'='));
 const gen=k=>get(k).filter(l=>l.includes(' stage=gen '));
 const mode=tag.replace(/\d+$/,'');
 assert(['base','flash','wide','multi','two','pair','quad','four','tight'].includes(mode));
 const width=({multi:8,wide:8,pair:2,two:2,four:4,quad:4})[mode]||1;
 const wide=width>1,fuse=width===8,count=wide?32:34;
 const flash=['flash','multi','pair','four','tight'].includes(mode);
 assert.equal(end.status,0);assert.equal(end.tag,tag);
 const opts={...original.opts,AIOS_CPU_WAVE:String(width),AIOS_Q4_THREADS:fuse?'12':'10',
  AIOS_LAB_COLD_FUSE:fuse?'decode':'0',AIOS_LAB_Q8_Z_SPLIT:'0',AIOS_DX_VERIFY:'0'};
 if(flash){
  opts.AIOS_LAB_DFLASH2='output/dflash2-radixark-cb9d9b2.safetensors';opts.AIOS_LAB_DFLASH_CHECK='0';
  if(mode==='tight')opts.AIOS_CPU_WAVE_DEPTH='3';
 }
 assert.deepEqual(head.opts,opts);
 for(const [file,hash] of Object.entries(original.hashes))
  if(!file.endsWith('0093-experts.tsv')&&!file.startsWith('output/aios-lab/'))assert.equal(head.hashes[file],hash);
 const input='docs/benchmark/inference-sets/'+(wide?'records/0096-dflash2/short.tsv':'0096-dflash2.tsv');
 assert.deepEqual(head.args,[original.args[0],'--set='+input,'16','96']);
 const crypto=require('node:crypto');
 assert.equal(head.hashes[input],crypto.createHash('sha256').update(fs.readFileSync(input)).digest('hex'));
 const binaries=['aios-lab.exe','aios_dx12.dll'].map(f=>head.hashes['output/aios-lab/release/'+f]);
 assert(binaries.every(h=>/^[0-9a-f]{64}$/.test(h)));
 assert.equal(get("dflash2").length,+flash);
 if(flash)assert.equal(get('dflash2')[0],"dflash2=50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d layers=5 width=8 top=16 check=false");
 assert.equal(get("dflash_check").length,0);
 assert.match(get('waves')[0],flash?/mtp=false/:/mtp=true/);
 assert.equal(val(get('dx12_mode')[0],'bytes'),1327104000);
 assert.match(get('waves')[0],/wfmt=Q8 threads=\d+ cap=96 residual=false prefix=16 .*mtp=\w+ kv=fp32 .*joint=true/);
 assert.equal(val(get('waves')[0],'threads'),fuse?12:10);
 assert.equal(val(get('waves')[0],'waves'),width);
 assert.equal(val(get('hot_k')[0],'hot_k'),39);
 assert.match(get('dense_calls')[0],/overlap=true/);
 const schedule=get('schedule');
 assert.equal(schedule.length,count/width);
 for(const l of schedule){
  assert.equal(val(l,'threads'),fuse?12:10);
  assert(l.includes('pinned_threads=true pinned_cold=true'));
 }
 const req=get('request'),done=get('done'),waves=get('wave'),phase=get('phase'),moe=gen('moe'),overlap=gen('overlap');
 assert.equal(req.length,count);assert.equal(done.length,count);
 for(const arr of [waves,phase,moe,overlap,gen('core')])assert.equal(arr.length,count/width);
 const ids=done.map((l,i)=>{
  assert.equal(val(l,'done'),i);assert.equal(val(req[i],'request'),i);
  const stop=l.match(/stop=(\w+)/)[1],seq=JSON.parse(l.split(' tokens=')[1]);
  assert.equal(seq.length,val(l,'output'));
  assert(stop==='limit'?seq.length===val(req[i],'limit'):stop==='eos'&&[248044,248046].includes(seq.at(-1)));
  return {seq,stop};
 });
 const lengths=req.map((l,i)=>{
  const n=JSON.parse(l.split(' ids=')[1]).length;
  assert.equal(n,val(done[i],'input'));
  assert(n+val(l,'limit')<=2048);
  assert.equal(val(l,'limit'),Number(sets[i].split('\t')[3]));
  return n;
 });
 ref??={req,ids,binaries};assert.deepEqual(binaries,ref.binaries);
 assert.deepEqual(req,ref.req.slice(0,count));
 changes[tag]=ids.flatMap((r,i)=>JSON.stringify(r)===JSON.stringify(ref.ids[i])?[]:[i]);
 const steps=waves.map((l,i)=>{
  assert.equal(val(l,'wave'),i);assert.equal(val(l,'lanes'),width);
  const s=Array.from(l.matchAll(/\(([\d.]+), (\d+), (\d+), (\d+)\)/g),m=>m.slice(1).map(Number));
  assert(s.every(([dt,n,p,k])=>n>=1&&n+p<=16&&k<=p&&(!flash||p<=n*7)));
  assert.equal(sum(s.slice(1).map(x=>x[1]+x[3])),val(l,'decoded'));
  return s;
 });
 for(const [i,l] of waves.entries()){
  const counters=get('reuse_wave')[i];
  assert.equal(val(counters,'reuse_wave'),i);
  const bins=(a,b)=>[...l.split(' '+a+'=')[1].split(' ')[0].split(',').map(Number),
    ...JSON.parse(counters.match(new RegExp(b+'=(\\[[^\\]]*\\])'))[1])];
  const proposals=bins('proposed','extra5_8'),kept=bins('kept','kept5_8');
  assert.equal(sum(proposals),val(l,'attempted'));
  assert.equal(sum(kept),val(l,'accepted'));
  assert(kept.every((n,j)=>n<=proposals[j]&&(!j||(n<=kept[j-1]&&proposals[j]<=proposals[j-1]))));
  if(flash){
   assert.equal(proposals[7],0);
   assert(steps[i].every(([ms,n,p])=>p<=n*Math.min(7,Math.floor(16/n)-1)));
   assert.equal(steps[i][0][2],0);
  }
  assert.equal(val(l,'depth'),flash?(mode==="tight"?3:7):4);
  assert.equal(val(l,'prefetch'),0);assert.equal(val(l,'useful'),0);
  assert.equal(sum(steps[i].map(s=>s[2])),val(l,'attempted'));
  assert.equal(sum(steps[i].map(s=>s[3])),val(l,'accepted'));

 }
 assert.equal(get('cold_jobs').length,+fuse);
 if(fuse){
  assert.equal(val(get('cold_jobs')[0],'cold_jobs'),sum(fields(phase,'gen_fuse')));
  assert(sum(fields(phase,'gen_fuse'))>0);
 }else assert.equal(sum(fields(phase,'gen_fuse')),0);
 const csv=read(tag+'.csv').map(l=>l.split(',').map(Number)).filter(a=>a.length===5&&a[2]>0);
 const tokens=sum(fields(waves,'decoded'));
 assert(csv.length>0);
 assert.equal(tokens,sum(ids.map(x=>x.seq.length-1)));
 const slices=waves.map((line,i)=>({line,phase:phase[i],moe:moe[i],core:gen("core")[i],steps:steps[i].slice(1),
   req:done.slice(i*width,(i+1)*width),input:lengths.slice(i*width,(i+1)*width)}));
 return {slices,mode,width,resources:{denseWaitMs:val(get("dense_calls")[0],"dense_wait_ms"),cpuPct32:val(get('peak_bytes').at(-1),'cpu_ms')/end.wall/320,
  gpuPct:mean(csv.map(a=>a[1])),peakMiB:Math.max(...csv.map(a=>a[2])),wall:end.wall,
  peakWorkingMiB:Math.max(...fields(get('peak_bytes'),'peak_bytes'))/1048576}};
}
function stats(data){
 const waves=data.map(d=>d.line),steps=data.flatMap(d=>d.steps),req=data.flatMap(d=>d.req);
 const elapsed=waves.map(l=>val(l,'last')-val(l,'first')),tokens=sum(fields(waves,'decoded'));
 const inputs=data.flatMap(d=>d.input);
 const m={tokens,seconds:sum(elapsed),tps:tokens/sum(elapsed),e2e:(tokens+req.length)/sum(fields(waves,'last')),
  eos:req.filter(x=>x.includes(' stop=eos ')).length,
  firstWaveMs:val(waves[0],'first')*1000,
  widthMax:Math.max(...steps.map(x=>x[1]+x[2])),
  saturatedSteps:steps.filter(x=>x[1]+x[2]===16).length,
  nonemptySteps:steps.filter(x=>x[2]>0).length,
  fullAcceptSteps:steps.filter(x=>x[2]>0&&x[2]===x[3]).length,
  partialSteps:steps.filter(x=>x[3]>0&&x[3]<x[2]).length,
  rejectSteps:steps.filter(x=>x[2]>0&&!x[3]).length,
  requests:req.length,inputRange:[Math.min(...inputs),Math.max(...inputs)],elapsed,medianTTFTms:pct(fields(req,'ttft'),.5)*1000,
  ttftP95ms:pct(fields(req,'ttft'),.95)*1000,gapP95ms:pct(steps.map(x=>x[0]),.95),
  steps:steps.length,perStep:tokens/steps.length,attempts:sum(steps.map(s=>s[2])),accepted:sum(steps.map(s=>s[3])),
  medianPerRequestTps:pct(req.map(l=>(val(l,'output')-1)/(val(l,'total')-val(l,'ttft'))),.5),
  linMs:sum(fields(data.map(d=>d.core),'lin_in'))/1e6/tokens,
  hitMs:sum(fields(data.map(d=>d.moe),'hit_ms'))/tokens,waitMs:sum(fields(data.map(d=>d.phase),'gen_wait'))/tokens,
  draftMs:sum(fields(data.map(d=>d.phase),'gen_draft'))/tokens,
  singleLaneDepth:val(waves[0],'lanes')!==1?undefined:['proposed','kept'].map((k,i)=>Array.from({length:7},(_,j)=>sum(steps.map(x=>+(x[2+i]>j))))),
  miss:sum(fields(data.map(d=>d.phase),'gen_miss'))/tokens};
 return m;
}
function summary(data){
 const slice=(a,b)=>stats(data.flatMap(r=>r.slices.slice(a,b)));
 const m={short:slice(0,32),resources:data.map(d=>d.resources)};
 if(data[0].width===1)Object.assign(m,{long:slice(32),n128:slice(32,33),n256:slice(33),all:slice(0)});
 return m;
}
for(const tag of tags){
 runs[tag]=load(tag);results[tag]=summary([runs[tag]]);
}
for(const mode of new Set(Object.values(runs).map(r=>r.mode))){
 const a=Object.values(runs).filter(r=>r.mode===mode);results[mode]=summary(a);
}
for(const [a,b] of [['base','flash'],['wide','multi'],['two','pair'],['quad','four'],['base','tight']]){
 if(!results[a]||!results[b])continue;
 // A live run can finish the second pass of one arm first. Only compare
 // completed, balanced arms. All runs still undergo token-by-token checks.
 if(results[a].resources.length!==results[b].resources.length)continue;
 const cmp=comparisons[a+'-'+b]={};
 for(const k of results[a].long===undefined?['short']:['short','long','n128','n256','all']){
  const m=results[a][k],n=results[b][k];
  assert.equal(n.tokens,m.tokens);
  const delta=(x,y)=>100*(y/x-1);
  const groups=k==='short'?32/runs[tags.find(t=>runs[t].mode===a)].width:k==='all'?34:k==='long'?2:1;
  const byBatch=Array.from({length:groups},(_,i)=>{
   const time=s=>mean(s.elapsed.filter((_,j)=>j%groups===i));
   return delta(time(n),time(m));
  });
  cmp[k]={change:delta(m.tps,n.tps),includingFirst:delta(m.e2e,n.e2e),faster:byBatch.filter(x=>x>0).length,byBatch};
 }
}
console.log(JSON.stringify({results,comparisons,changes},(_,n)=>typeof n==='number'?+n.toFixed(5):n,2));
assert(Object.values(changes).every(a=>!a.length),'token/stop difference recorded');
