// Recompute all metrics directly from the retained logs.
const fs=require('node:fs'),assert=require('node:assert/strict');
const read=file=>fs.readFileSync(__dirname+'/'+file,'utf8').trim().split(/\r?\n/);
const sum=a=>a.reduce((s,x)=>s+x,0),mean=a=>sum(a)/a.length;
const pct=(a,p)=>a.slice().sort((x,y)=>x-y)[Math.ceil(a.length*p)-1];
function val(line,key){
 const m=line.match(new RegExp('\\b'+key+'=([\\d.]+)')); assert(m,key+' missing');return Number(m[1]);
}
const fields=(a,k)=>a.map(l=>val(l,k));
const tags=process.argv.slice(2);
assert(tags.length && new Set(tags).size===tags.length,'supply unique run IDs');
const results={},runs={},changes={};
let ref;
function load(tag){
 const raw=read(tag+'.txt'),head=JSON.parse(raw[0]),end=JSON.parse(raw.at(-1));
 const get=k=>raw.filter(l=>l.startsWith(k+'='));
 const gen=k=>get(k).filter(l=>l.includes(' stage=gen '));
 const long=tag.startsWith('long'),mode=tag.replace(/^long/,'').replace(/\d+$/,'');
 const wide=['wide','eight'].includes(mode),fuse=wide,guard=['guard','pin'].includes(mode);
 const width=wide?8:1,count=guard?4:long?2:32;
 assert.equal(end.status,0);assert.equal(end.tag,tag);
 const quad=guard||['quad','eight','mix'].includes(mode);
 const adapt=['depth','mix','guard'].includes(mode);
 const draft=guard||['read','mix'].includes(mode);
 assert.equal(head.opts.AIOS_LAB_QUAD_HITS,guard?'verify':quad?'1':'0');
 assert.equal(head.opts.AIOS_LAB_DRAFT_PREFETCH,draft?'1':'0');
 assert.equal(head.opts.AIOS_LAB_ADAPT_DEPTH,adapt||mode==='pin'?'1':'0');
 assert.equal(head.opts.AIOS_LAB_COLD_FUSE,wide?'decode':'0');
 assert.equal(head.opts.AIOS_CPU_WAVE_DEPTH,mode==='pin'?'2':'auto');
 const exp=get('experiment');
 assert.equal(exp.length,quad||adapt||draft?count/width:0);
 for(const l of exp){
  assert(l.includes('adaptive='+adapt));assert(l.includes('checked='+guard));
  if(!draft)assert.equal(val(l,'draft_probes'),0);
  if(!quad)assert.equal(val(l,'quad_vectors'),0);
 }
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
 if(guard){
  const previous=read('../0091-q8-verify/guard1.txt');
  assert.deepEqual(previous.filter(l=>l.startsWith('request=')), req);
  assert.deepEqual(previous.filter(l=>l.startsWith('done=')).map(l=>l.split(' stop=')[1].split(' ')[0]+' '+l.split(' tokens=')[1]),
    done.map(l=>l.split(' stop=')[1].split(' ')[0]+' '+l.split(' tokens=')[1]));
 }
 const invariant={...head,opts:{...head.opts},req};
 if(long)assert.deepEqual(req.map(l=>val(l,'limit')),[128,256]);
 for(const k of ['AIOS_CPU_WAVE','AIOS_Q4_THREADS','AIOS_LAB_QUAD_HITS','AIOS_LAB_ADAPT_DEPTH','AIOS_LAB_DRAFT_PREFETCH','AIOS_CPU_WAVE_DEPTH','AIOS_LAB_COLD_FUSE'])delete invariant.opts[k];
 ref??={invariant,ids};
 assert.deepEqual(invariant,ref.invariant);
 changes[tag]=ids.flatMap((r,i)=>JSON.stringify(r)===JSON.stringify(ref.ids[i])?[]:[i]);
 const steps=waves.map((l,i)=>{
  assert.equal(val(l,'wave'),i);assert.equal(val(l,'lanes'),width);
  const s=Array.from(l.matchAll(/\(([\d.]+), (\d+), (\d+), (\d+)\)/g),m=>m.slice(1).map(Number));
  assert.equal(sum(s.slice(1).map(x=>x[1]+x[3])),val(l,'decoded'));
  return s;
 });
 for(const [i,l] of waves.entries()){
  assert.equal(val(l,'depth'),mode==='pin'?2:4);
  assert(val(l,'useful')<=val(l,'prefetch'));
  assert.equal(sum(steps[i].map(s=>s[2])),val(l,'attempted'));
  assert.equal(sum(steps[i].map(s=>s[3])),val(l,'accepted'));
  if(adapt)assert.equal(sum(JSON.parse(exp[i].match(/caps=(\[[^\]]+\])/)[1])),steps[i].length-1);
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
 return {tokens, waves,phase,moe,overlap,exp,
  cpuMs:val(get('peak_bytes').at(-1),'cpu_ms'),gpu:csv.map(a=>a[1]),
  peakWorkingMiB:Math.max(...fields(get('peak_bytes'),'peak_bytes'))/1048576,
  steps:steps.flatMap(s=>s.slice(1)),width,wall:end.wall,peak:Math.max(...csv.map(a=>a[2])),
  rss:Math.max(...fields(get('peak_bytes'),'rss_bytes'))/1048576};
}
function summary(data){
 const collect=k=>data.flatMap(r=>r[k]);
 const waves=collect('waves'),phase=collect('phase'),steps=collect('steps'),moe=collect('moe'),overlap=collect('overlap');
 const tokens=sum(data.map(r=>r.tokens)),elapsed=waves.map(l=>val(l,'last')-val(l,'first'));
 const per=(ls,k)=>sum(fields(ls,k))/tokens;
 const m={tokens,seconds:sum(elapsed),tps:tokens/sum(elapsed),e2e:(tokens+sum(fields(waves,'lanes')))/sum(fields(waves,'last')),
  elapsed,medianTTFTms:pct(fields(waves,'first'),0.5)*1000,gapP95ms:pct(steps.map(x=>x[0]),0.95),
  peakMiB:Math.max(...data.map(r=>r.peak)),rssMiB:Math.max(...data.map(r=>r.rss)),
  steps:steps.length,perStep:tokens/steps.length,attempts:sum(steps.map(s=>s[2])),accepted:sum(steps.map(s=>s[3])),
  msPerToken:sum(elapsed)*1000/tokens};
 for(const k of ['gen_miss','gen_wait','gen_hot','gen_moe','gen_draft','gen_fuse'])m[k]=per(phase,k);
 for(const k of ['hit_ms','cold_ms','dense_ms','read_ms'])m[k]=per(moe,k);
 m.groups=sum(fields(overlap,'groups'));
 if(m.groups)m.hiddenFraction=sum(fields(overlap,'hidden'))/m.groups;
 const exp=collect('exp');
 m.cpuPct32=sum(collect('cpuMs'))/(sum(collect('wall'))*320);
 m.avgGpuPct=mean(collect('gpu'));
 m.peakWorkingMiB=Math.max(...collect('peakWorkingMiB'));
 m.ttftP95ms=pct(fields(waves,'first'),0.95)*1000;
 m.loadMsExcluded=true;
 if(waves.length===2*data.length && data[0].width===1){
  m.byLength=[0,1].map(i=>sum(data.map(r=>val(r.waves[i],'decoded'))) /
    sum(data.map(r=>val(r.waves[i],'last')-val(r.waves[i],'first'))));
 }
 for(const k of ['quad_vectors','changes','draft_probes','predict_ms'])m[k]=sum(fields(exp,k));
 for(const k of ['prefetch','useful'])m[k]=sum(fields(waves,k));
 m.caps=[0,1,2,3].map(i=>sum(exp.map(l=>JSON.parse(l.match(/caps=(\[[^\]]+\])/)[1])[i])));
 return m;
}
for(const tag of tags){runs[tag]=load(tag);results[tag]=summary([runs[tag]]);}
for(const mode of new Set(tags.map(t=>t.replace(/\d+$/,'')))){
 const both=tags.filter(t=>t.replace(/\d+$/,'')===mode).map(t=>runs[t]);
 if(both.length>1)results[mode]=summary(both);
}
// Treat repeated prompts as paired observations. Preserve baseline #2 as
// a separate drift check for the forward and reverse single-stream passes.
const comparisons={};
for(const [a,b] of [['base','quad'],['base','depth'],['base','read'],['base','mix'],['wide','eight'],
 ['longbase','longquad'],['longbase','longdepth'],['longbase','longread'],['longbase','longmix']]){
 const ids=[a+'1',a+(a==='base'?'3':'2'),b+'1',b+'2'];
 if(!ids.every(id=>runs[id]))continue;
 const [x,y,c,d]=ids.map(id=>runs[id]);
 const old=summary([x,y]),trial=summary([c,d]);
 results[a+'Paired']=old;
 const ratio=(after,before)=>100*(after/before-1);
 const pairs=old.elapsed.length/2;
 const deltas=Array.from({length:pairs},(_,i)=>
  ratio(old.elapsed[i]+old.elapsed[i+pairs],trial.elapsed[i]+trial.elapsed[i+pairs]));
 comparisons[b]={ids,baseline:old.tps,candidate:trial.tps,changePct:ratio(trial.tps,old.tps),
  withFirstPct:ratio(trial.e2e,old.e2e),forwardPct:ratio(results[ids[2]].tps,results[ids[0]].tps),
  reversePct:ratio(results[ids[3]].tps,results[ids[1]].tps),fasterBatches:deltas.filter(x=>x>0).length,
  batches:pairs,perBatchPct:deltas,medianBatchPct:(pct(deltas,.5)+pct(deltas,.5+1/pairs))/2};
}
console.log(JSON.stringify({results,changes,comparisons},(_,n)=>typeof n==='number'?+n.toFixed(5):n,2));
assert(Object.values(changes).every(a=>!a.length),'token/stop difference recorded');
