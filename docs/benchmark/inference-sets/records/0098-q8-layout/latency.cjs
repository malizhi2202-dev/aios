// Reproduce the 0098 aggregates first, then pair individual synchronized waves.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {execFileSync} = require('node:child_process');
const sum = xs => xs.reduce((a,b) => a+b,0);
const field = (l,k) => {
  const m = l.match(new RegExp('\\b'+k+'=([\\d.]+)'));
  assert(m,k);
  return Number(m[1]);
};
const q = (xs,p) => xs.slice().sort((a,b)=>a-b)[Math.ceil(xs.length*p)-1];
function waves(tag, stage, archived) {
  const lines = fs.readFileSync(__dirname+'/'+tag+'.txt','utf8').trim().split(/\r?\n/);
  const group = k => lines.filter(l=>l.startsWith(k+'=') &&
    (!['core','moe','overlap'].includes(k) || l.includes(' stage='+stage+' ')));
  const data = group('wave').map((w,id)=>{
    const phase = group('phase')[id], core = group('core')[id], over = group('overlap')[id], moe=group('moe')[id];
    const p = k=>field(phase,stage+'_'+k);
    const ns = k=>field(core,k)/1e6;
    const count = field(w,'lanes'), done=group('done').slice(id*count,(id+1)*count);
    assert.equal(field(core,'core'),id);
    assert.equal(field(phase,'phase'),id);
    assert.equal(field(over,'overlap'),id);
    assert.equal(p('fuse'),0);
    const first=field(w,'first');
    assert(done.every(d=>Math.abs(field(d,'ttft')-first)<1e-6));
    const steps=Array.from(w.matchAll(/\(([\d.]+), (\d+), (\d+), (\d+)\)/g),
      m=>m.slice(1).map(Number)).slice(1);
    const ms=1000*(stage==='pre'?first:field(w,'last')-first);
    const parts={
      mix:ns('mix_att')+ns('mix_ffn'),
      input:ns('lin_in')+ns('full_in'), output:ns('lin_out')+ns('full_out'),
      save:ns('save'), state:ns('state')+ns('prep'), kv:ns('kv'), ple:ns('ple'),
      cold:p('wait'),hot:p('hot'),moeWithoutWait:p('moe')-p('wait')-p('hot'),
      head:p('head'),draft:p('draft'),rollback:ns('rollback')
    };
    parts.unassigned=ms-sum(Object.values(parts));
    if(stage==='gen'){
      assert(Math.abs(sum(steps.map(s=>s[0]))-ms)<.001);
      assert.equal(sum(steps.map(s=>s[1]+s[3])),field(w,'decoded'));
    }
    return {id, requests:done.map(d=>field(d,'done')), n:stage==='pre'?count:field(w,'decoded'),
      rows:field(core,'rows'), calls:field(core,'calls'), ms,parts,miss:p('miss'),
      coldCompute:field(moe,'cold_ms'), tail:field(over,'tail_ns')/1e6,groups:field(over,'groups'),steps};
  });
  const time=sum(data.map(x=>x.ms));
  if(stage==='gen') assert(Math.abs(1000*sum(data.map(x=>x.n))/time-archived.tps)<1e-5);
  else assert(Math.abs(q(data.flatMap(x=>x.requests.map(()=>x.ms)),.95)-archived.ttft95)<1e-5);
  return data;
}
// Stratify using the actual active streams and the number of target rows.
// The timing tuple includes proposal and any state replay, not just projection.
function widths(steps){
  const result={};
  for(const [before,lanes,extra,kept,after] of steps){
    const key=lanes+'x'+(lanes+extra);
    const s=result[key]??={calls:0,tokens:0,before:0,after:0,delta:0};
    s.calls++;
    s.tokens+=lanes+kept;
    s.before+=before;
    s.after+=after;
    s.delta+=after-before;
  }
  return result;
}
function compare(base,candidate,stage,runs){
  const lhs=waves(base,stage,runs[base]).slice(0,32), rhs=waves(candidate,stage,runs[candidate]).slice(0,32);
  assert.equal(lhs.length,rhs.length);
  const rows=lhs.map((x,i)=>{
    const y=rhs[i];
    for(const key of ['id','requests','rows','calls','n']) assert.deepEqual(x[key],y[key]);
    assert.deepEqual(x.steps.map(v=>v.slice(1)),y.steps.map(v=>v.slice(1)));
    const diff=Object.fromEntries(Object.keys(x.parts).map(k=>[k,y.parts[k]-x.parts[k]]));
    const delta=y.ms-x.ms;
    assert(Math.abs(sum(Object.values(diff))-delta)<1e-6);
    const projection=diff.input+diff.output+diff.mix;
    const peakStep=Math.max(...x.steps.map((s,j)=>y.steps[j][0]-s[0]));
    return {wave:i,requests:x.requests,n:x.n,rows:x.rows,calls:x.calls,
      before:x.ms,after:y.ms,delta,projection,deltaParts:diff,
      misses:[x.miss,y.miss],groups:[x.groups,y.groups],tail:[x.tail,y.tail],
      coldCompute:[x.coldCompute,y.coldCompute],
      ...(stage==='gen'?{peakStep,byWidth:widths(x.steps.map((s,j)=>[...s,y.steps[j][0]]))}:{})};
  });
  const summarize=scope=>{
    const total=k=>sum(scope.map(r=>r[k]));
    const diff=Object.fromEntries(Object.keys(scope[0].deltaParts).map(k=>
      [k,sum(scope.map(r=>r.deltaParts[k]))]));
    return {n:total('n'),before:total('before'),after:total('after'),delta:total('delta'),
      slower:scope.filter(r=>r.delta>0).length, projection:total('projection'),
      tails:sum(scope.map(r=>r.tail[1]-r.tail[0])),diff};
  };
  const steps=lhs.flatMap((x,i)=>x.steps.map((s,j)=>[...s,rhs[i].steps[j][0]]));
  return {base,candidate,all:summarize(rows),afterFirstWave:summarize(rows.slice(1)),
    ...(stage==='gen'?{byWidth:widths(steps)}:{}),rows};
}
const report={};
for(const [key,file,stage,width,mode,rounds] of [
  ['mix1short','results','gen',1,'mix',[1,2]],
  ['mix2','results','gen',2,'mix',[1,2]],
  ['swap2','two','gen',2,'swap',[3,4]],
  ['mix4','results','gen',4,'mix',[1,2]],
  ['first4','results','pre',4,'mix',[1,2]]
]){
  const archive=require('./'+file+'.json');
  const tags=rounds.flatMap(i=>['base'+width+'_'+i,mode+width+'_'+i]);
  const check=JSON.parse(execFileSync(process.execPath,[__dirname+'/audit.cjs',...tags]));
  for(const tag of tags)assert.deepEqual(check.runs[tag],archive.runs[tag]);
  report[key]=rounds.map(i=>compare('base'+width+'_'+i,mode+width+'_'+i,stage,check.runs));
}
// Add across paired observations before dividing. Keep prefill separate,
// since 'first' is a wall time for an entire simultaneous wave.
function pooled(group) {
  const rows=group.flatMap(r=>r.rows);
  const delta=sum(rows.map(r=>r.delta));
  const parts=Object.fromEntries(Object.keys(rows[0].deltaParts).map(k=>
    [k,sum(rows.map(r=>r.deltaParts[k]))]));
  const before=sum(rows.map(r=>r.before)), after=sum(rows.map(r=>r.after));
  if(!group[0].byWidth) {
    const first=rows.filter(r=>r.wave===0);
    const later=rows.filter(r=>r.wave!==0);
    return {firstMs:first.map(r=>[r.before,r.after]),firstDeltaMs:sum(first.map(r=>r.delta)),
      laterDeltaMs:sum(later.map(r=>r.delta)),laterFaster:later.filter(r=>r.delta<0).length,
      laterCount:later.length,deltaMs:delta};
  }
  const classes={};
  for(const r of rows)for(const [key,v] of Object.entries(r.byWidth)){
    const [active,width]=key.split('x').map(Number);
    const bucket=active>=2?'concurrent':width===1?'one':width===2?'two':'threePlus';
    const stats=classes[bucket]??={calls:0,tokens:0,before:0,after:0,delta:0};
    for(const field of Object.keys(stats)) stats[field]+=v[field];
  }
  const n=sum(rows.map(r=>r.n));
  assert.equal(sum(Object.values(classes).map(v=>v.tokens)),n);
  assert(Math.abs(sum(Object.values(classes).map(v=>v.delta))-delta)<.005);
  return {n,deltaMs:delta,tps:[1000*n/before,1000*n/after],deltaPct:100*(before/after-1),
    parts,classes};
}
const totals=Object.fromEntries(Object.entries(report).map(([k,r])=>[k,pooled(r)]));
const format=(_,v)=>typeof v==='number'?+v.toFixed(5):v;
console.log(JSON.stringify(process.argv.includes('--waves')?report:totals,format,2));
