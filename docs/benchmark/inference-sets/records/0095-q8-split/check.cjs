// Recompute all metrics directly from the retained logs.
const fs=require('node:fs'),assert=require('node:assert/strict');
const read=file=>fs.readFileSync(__dirname+'/'+file,'utf8').trim().split(/\r?\n/);
const sum=a=>a.reduce((s,x)=>s+x,0),mean=a=>sum(a)/a.length;
const pct=(a,p)=>a.slice().sort((x,y)=>x-y)[Math.ceil(a.length*p)-1];
function val(line,key){
 const m=line.match(new RegExp('\\b'+key+'=([\\d.]+)')); assert(m,key+' missing');return Number(m[1]);
}
const fields=(a,k)=>a.map(l=>val(l,k));
const tags=process.argv.length>2?process.argv.slice(2):'base1 fuse1 auto1 auto2 fuse2 base2 wide1 fixed1 live1 live2 fixed2 wide2'.split(' ');
assert.equal(tags[0].replace(/\d+$/,''),'base');
assert.equal(tags.length,new Set(tags).size);
const runs={},changes={},results={},comparisons={};
const original=JSON.parse(read('../0093-q8-experts/base1.txt')[0]);
const sets=read('../../0095-split.tsv').slice(1);
assert.deepEqual(read('short.tsv').slice(1),sets.slice(0,32));
let ref;
function load(tag){
 const raw=read(tag+'.txt'),head=JSON.parse(raw[0]),end=JSON.parse(raw.at(-1));
 const get=k=>raw.filter(l=>l.startsWith(k+'='));
 const gen=k=>get(k).filter(l=>l.includes(' stage=gen '));
 const mode=tag.replace(/\d+$/,'');
 assert(['wide','fixed','live','base','fuse','auto'].includes(mode));
 const wide=['wide','fixed','live'].includes(mode),fuse=wide;
 const width=wide?8:1,count=wide?32:34;
 assert.equal(end.status,0);assert.equal(end.tag,tag);
 const split=['fuse','fixed'].includes(mode)?'1':['auto','live'].includes(mode)?'auto':'0';
 assert.deepEqual(head.opts,{...original.opts,AIOS_CPU_WAVE:String(width),AIOS_Q4_THREADS:wide?'12':'10',
  AIOS_LAB_COLD_FUSE:wide?'decode':'0',AIOS_LAB_Q8_Z_SPLIT:split,AIOS_DX_VERIFY:'0'});
 for(const [file,hash] of Object.entries(original.hashes))
  if(!file.endsWith('0093-experts.tsv')&&!file.startsWith('output/aios-lab/'))assert.equal(head.hashes[file],hash);
 const input='docs/benchmark/inference-sets/'+(wide?'records/0095-q8-split/short.tsv':'0095-split.tsv');
 assert.deepEqual(head.args,[original.args[0],'--set='+input,'16','96']);
 const crypto=require('node:crypto');
 assert.equal(head.hashes[input],crypto.createHash('sha256').update(fs.readFileSync(input)).digest('hex'));
 const binaries=['aios-lab.exe','aios_dx12.dll'].map(f=>head.hashes['output/aios-lab/release/'+f]);
 assert(binaries.every(h=>/^[0-9a-f]{64}$/.test(h)));
 const logs=get('z_auto'),bins=get('z_width');
 const total=val(get('dense_calls')[0],'dense_calls')*3/4;
 assert.equal(get('experiment').length,0);
 assert.equal(logs.length,split==='0'?0:1);
 const z=logs[0],gpu=z?val(z,'split'):0,cpu=z?val(z,'cpu'):total;
 assert.equal(cpu+gpu,total);
 if(z){
  assert(z.startsWith('z_auto='+(split==='auto')+' '));
  assert.equal(val(z,'z_checked'),0);
  assert.equal(gpu,sum(fields(bins,'split')));assert.equal(cpu,sum(fields(bins,'cpu')));
  assert(gpu>0);assert(split==='1'?cpu===0:cpu>0);
 }
 assert.equal(val(get('dx12_mode')[0],'bytes'),1327104000+(z?30*1536*64*36:0));
 assert.match(get('waves')[0],/wfmt=Q8 threads=\d+ cap=96 residual=false prefix=16 .*mtp=true kv=fp32 .*joint=true/);
 assert.equal(val(get('waves')[0],'threads'),wide?12:10);
 assert.equal(val(get('waves')[0],'waves'),width);
 assert.equal(val(get('hot_k')[0],'hot_k'),39);
 assert.match(get('dense_calls')[0],/overlap=true/);
 const schedule=get('schedule');
 assert.equal(schedule.length,count/width);
 for(const l of schedule){
  assert.equal(val(l,'threads'),wide?12:10);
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
  assert.equal(sum(s.slice(1).map(x=>x[1]+x[3])),val(l,'decoded'));
  return s;
 });
 for(const [i,l] of waves.entries()){
  assert.equal(val(l,'depth'),4);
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
 return {slices,mode,width,resources:{gpu,cpu,switches:z?val(z,"switches"):0,denseWaitMs:val(get("dense_calls")[0],"dense_wait_ms"),cpuPct32:val(get('peak_bytes').at(-1),'cpu_ms')/end.wall/320,
  gpuPct:mean(csv.map(a=>a[1])),peakMiB:Math.max(...csv.map(a=>a[2])),wall:end.wall,
  peakWorkingMiB:Math.max(...fields(get('peak_bytes'),'peak_bytes'))/1048576}};
}
function stats(data){
 const waves=data.map(d=>d.line),steps=data.flatMap(d=>d.steps),req=data.flatMap(d=>d.req);
 const elapsed=waves.map(l=>val(l,'last')-val(l,'first')),tokens=sum(fields(waves,'decoded'));
 const inputs=data.flatMap(d=>d.input);
 const m={tokens,seconds:sum(elapsed),tps:tokens/sum(elapsed),e2e:(tokens+req.length)/sum(fields(waves,'last')),
  requests:req.length,inputRange:[Math.min(...inputs),Math.max(...inputs)],elapsed,medianTTFTms:pct(fields(req,'ttft'),.5)*1000,
  ttftP95ms:pct(fields(req,'ttft'),.95)*1000,gapP95ms:pct(steps.map(x=>x[0]),.95),
  steps:steps.length,perStep:tokens/steps.length,attempts:sum(steps.map(s=>s[2])),accepted:sum(steps.map(s=>s[3])),
  medianPerRequestTps:pct(req.map(l=>(val(l,'output')-1)/(val(l,'total')-val(l,'ttft'))),.5),
  linMs:sum(fields(data.map(d=>d.core),'lin_in'))/1e6/tokens,
  hitMs:sum(fields(data.map(d=>d.moe),'hit_ms'))/tokens,waitMs:sum(fields(data.map(d=>d.phase),'gen_wait'))/tokens,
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
for(const [a,b] of [['base','fuse'],['base','auto'],['fuse','auto'],['wide','fixed'],['wide','live'],['fixed','live']]){
 if(!results[a]||!results[b])continue;
 // A live run can finish the second pass of one arm first. Only compare
 // completed, balanced arms. All runs still undergo token-by-token checks.
 if(results[a].resources.length!==results[b].resources.length)continue;
 const cmp=comparisons[a+'-'+b]={};
 for(const k of results[a].long===undefined?['short']:['short','long','n128','n256','all']){
  const m=results[a][k],n=results[b][k];
  assert.equal(n.tokens,m.tokens);
  const delta=(x,y)=>100*(y/x-1);
  const groups=runs[tags.find(t=>runs[t].mode===a)].width===8?4:k==='short'?32:k==='all'?34:k==='long'?2:1;
  const byBatch=Array.from({length:groups},(_,i)=>{
   const time=s=>mean(s.elapsed.filter((_,j)=>j%groups===i));
   return delta(time(n),time(m));
  });
  cmp[k]={change:delta(m.tps,n.tps),includingFirst:delta(m.e2e,n.e2e),faster:byBatch.filter(x=>x>0).length,byBatch};
 }
}
console.log(JSON.stringify({results,comparisons,changes},(_,n)=>typeof n==='number'?+n.toFixed(5):n,2));
assert(Object.values(changes).every(a=>!a.length),'token/stop difference recorded');
