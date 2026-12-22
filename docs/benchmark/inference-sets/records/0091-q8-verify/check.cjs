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
const results={},runs={},changes={};
let ref;
function load(tag){
 const raw=read(tag+'.txt'),head=JSON.parse(raw[0]),end=JSON.parse(raw.at(-1));
 const get=k=>raw.filter(l=>l.startsWith(k+'='));
 const gen=k=>get(k).filter(l=>l.includes(' stage=gen '));
 const probe=/^(guard|probe)/.test(tag),fuse=/^(fuse|ready)/.test(tag),four=/^(cold|fuse)/.test(tag);
 const wide=/^(wide|ready)/.test(tag);
 const width=wide?8:four?4:1,count=tag.startsWith('guard')?4:32;
 assert.equal(end.status,0);assert.equal(end.tag,tag);
 assert.equal(head.opts.AIOS_LAB_VERIFY8,probe?'1':'0');
 assert.equal(head.opts.AIOS_LAB_COLD_FUSE,fuse?'decode':'0');
 assert.equal(head.opts.AIOS_CPU_WAVE_DEPTH,probe?'7':'auto');
 assert.match(get('waves')[0],/wfmt=Q8 threads=\d+ cap=96 residual=false prefix=16 .*mtp=true kv=fp32 .*joint=true/);
 assert.equal(val(get('waves')[0],'threads'),wide?12:10);
 assert.equal(val(get('waves')[0],'waves'),width);
 assert.equal(val(get('hot_k')[0],'hot_k'),39);
 assert.match(get('dense_calls')[0],/overlap=true/);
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
 const invariant={...head,opts:{...head.opts},req};
 for(const k of ['AIOS_CPU_WAVE','AIOS_Q4_THREADS','AIOS_LAB_VERIFY8','AIOS_CPU_WAVE_DEPTH','AIOS_LAB_COLD_FUSE'])delete invariant.opts[k];
 ref??={invariant,ids};
 assert.deepEqual(invariant,ref.invariant);
 changes[tag]=ids.flatMap((r,i)=>JSON.stringify(r)===JSON.stringify(ref.ids[i])?[]:[i]);
 const steps=waves.map((l,i)=>{
  assert.equal(val(l,'wave'),i);assert.equal(val(l,'lanes'),width);
  const s=Array.from(l.matchAll(/\(([\d.]+), (\d+), (\d+), (\d+)\)/g),m=>m.slice(1).map(Number));
  assert.equal(sum(s.slice(1).map(x=>x[1]+x[3])),val(l,'decoded'));
  return s;
 });
 const rows=get('verify8');
 assert.equal(rows.length,probe?steps.flat().length:0);
 for(const l of rows){
  const [ms,n,extra,kept]=steps[val(l,'verify8')][val(l,'step')];
  assert.equal(val(l,'width'),n+extra);assert.equal(val(l,'accepted'),kept);
  assert(val(l,'width')<=8 && val(l,'rollback_ns')<=val(l,'post_ns'));
 }
 assert.equal(get('cold_jobs').length,+fuse);
 if(fuse){
  assert.equal(val(get('cold_jobs')[0],'cold_jobs'),sum(fields(phase,'gen_fuse')));
  assert(sum(fields(phase,'gen_fuse'))>0);
 }else assert.equal(sum(fields(phase,'gen_fuse')),0);
 const csv=read(tag+'.csv').map(l=>l.split(',').map(Number)).filter(a=>a.length===5&&a[2]>0);
 const tokens=sum(fields(waves,'decoded'));
 assert.equal(tokens,sum(ids.map(x=>x.seq.length-1)));
 return {tokens, waves,phase,moe,overlap,rows:rows.filter(l=>val(l,'step')>0),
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
 const rows=collect('rows');
 if(rows.length){
  const full=rows.filter(l=>val(l,'width')===8);assert(full.length);
  const ms=k=>fields(full,k+'_ns').map(v=>v/1e6);
  const target=ms('target'),accepted=fields(full,'accepted'),rollback=mean(ms('rollback'));
  m.block={full:full.length,requests:new Set(fields(full,'verify8')).size,partial:rows.length-full.length,
   histogram:Array.from({length:8},(_,i)=>accepted.filter(x=>x===i).length),
   draftMs:mean(ms('draft')),targetMs:mean(target),p50:pct(target,.5),p95:pct(target,.95),rollbackMs:rollback,
   postIncludingRollback:mean(ms('post')),commit:1+mean(accepted)};
 }
 return m;
}
for(const tag of tags){runs[tag]=load(tag);results[tag]=summary([runs[tag]]);}
for(const mode of ['cold','fuse','wide','ready','base','probe']){
 const both=tags.filter(t=>t.startsWith(mode)).map(t=>runs[t]);
 if(both.length>1)results[mode]=summary(both);
}
console.log(JSON.stringify({results,changes},(_,n)=>typeof n==='number'?+n.toFixed(5):n,2));
assert(Object.values(changes).every(a=>!a.length),'token/stop difference recorded');

