'use strict';
// Offline acceptance. A complete row always comes from one frozen model and
// one prompt set. Never fill gaps by taking a maximum over different records.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {verifyRound}=require('./inference-round.cjs');
const {verifyRaw,occupancy,routeBook}=require('./qwen4-v2-raw.cjs');
const root=path.resolve(__dirname,'../docs/benchmark/inference-sets/records');
const target=new Map([[1,40],[2,60],[4,80],[8,100],[16,120]]);
const stops=new Set([248044,248046]);
function equalQuestions(a,b){
 const index=new Map(a.map(o=>[o.id,o]));
 assert.equal(a.length,index.size,'duplicate prompt ID');
 assert.equal(b.length,index.size,'missing answer');
 for(const o of b){
  const ref=index.get(o.id);assert(ref,'unexpected or duplicated answer');
  assert.equal(o.stop,ref.stop,'stopping condition changed');
  assert.deepEqual(o.ids,ref.ids,'generated tokens changed');
  index.delete(o.id);
 }
}
const {summary:sideSummary}=require('./qwen4-v2-assist.cjs');
function measure(rows,round,reference,verified){
 assert(rows.length,'missing measurements');
 const w=rows[0].width,goal=target.get(w);
 assert(goal,'unknown concurrency');
 const q=new Map(round.order.map(a=>[a.id,a]));
 const passes=[];
 for(const pass of [0,1]){
  const subset=rows.filter(r=>r.round===pass);
  let steps=0,ms=0,cycles=0,entire=0;
  const out=[];
  for(const r of subset){
   assert.equal(r.width,w);assert.equal(r.precision,0,'not original INT16 profile');
   const proof=verified?.get(r);
   if(proof){assert.equal(r.helpers,proof.helpers);assert.equal(r.assist,proof.mode);}
   else{assert.equal(r.helpers,0,'host compute path');assert.equal(r.assist,undefined,'missing GPU assignment evidence');}
   assert.equal(r.phases,1);assert.equal(r.shared,0,'unexpected shared request');
   assert.equal(r.outputs.length,w);assert.equal(r.times.length,w);
   assert(r.local_budget-r.local_after>=384*2**20,'local margin');
   assert(r.q4_output>0&&r.q4_router===r.q4_output);
   assert(Number.isFinite(r.decode_ms)&&r.decode_ms>=0);
   let tokens=0,max=0;
   for(const [j,o] of r.outputs.entries()){
    const prompt=q.get(o.id);assert(prompt);
    assert.equal(o.new,prompt.fresh);
    const n=o.ids.length;
    assert(n>0&&n<=prompt.limit);
    assert(o.ids.every(id=>Number.isInteger(id)&&id>=0&&id<248320));
    assert.equal(r.times[j].length,n);
    assert(!o.ids.slice(0,-1).some(id=>stops.has(id)));
    if(stops.has(o.ids[n-1]))assert.equal(o.stop,'eos');
    else{assert.equal(o.stop,'limit');assert.equal(n,prompt.limit);}
    tokens+=n-1;max=Math.max(max,n-1);
    out.push(o);
   }
   assert.equal(tokens,r.steps,'decode count must exclude first token');
   steps+=tokens;ms+=r.decode_ms;cycles+=max;
   entire+=r.setup_ms+r.first_ms+r.decode_ms;
  }
  assert.equal(out.length,q.size,'incomplete prompt coverage');
  assert(steps>0&&ms>0&&cycles>0);
  equalQuestions(reference,out);
  passes.push({steps,ms,cycles,entire,tps:1000*steps/ms});
 }
 assert.equal(rows.length,2*q.size/w,'unexpected extra pass');
 const total=k=>passes[0][k]+passes[1][k];
 const steps=total('steps'),ms=total('ms'),tps=1000*steps/ms;
 return {w,goal,steps,ms,tps,assistance:sideSummary(rows),occupancy:occupancy(rows),rate:tps/goal,gap:Math.max(0,goal-tps),msToSave:Math.max(0,ms/steps-1000/goal),
   active:steps/total('cycles'),meets:tps>=goal,both:passes.every(p=>p.tps>=goal),passes};
}
function classify(rows,result){
 assert(rows.length>0&&result.length===target.size);
 const diagnostic=rows.some(r=>r.clocked===1||r.observeSide===1||r.assist===1);
 return {diagnostic,achieved:!diagnostic&&result.every(x=>x.both)};
}
function evaluate(folder){
 assert(/^\d{4}-v2-q4-[a-z0-9-]+$/.test(folder),'unknown record name');
 const dir=path.join(root,folder);
 const load=f=>JSON.parse(fs.readFileSync(path.join(dir,f),'utf8'));
 const round=load('round.json'),data=load('results.json');verifyRound(round);
 const {createHash}=require('node:crypto');
 assert.equal(createHash('sha256').update(fs.readFileSync(path.join(dir,'programs.json'))).digest('hex'),round.hashes.programs);
 const raw=verifyRaw(dir,load('programs.json'),round);
 const profiles=new Map(),witnesses=routeBook(),verified=new WeakMap();
 for(const bundle of data.records){
  const runs=bundle.d?Object.values(bundle.d).flat():bundle.runs?bundle.runs.flat():[bundle];
  for(const run of runs){
   assert.equal(run.processTime.status,0);assert(run.head.dedicated_MiB>0);
   if(folder.startsWith('0259-'))assert.equal(run.head.native16,1);
   else assert.equal(run.head.int16_group,32);
   for(const r of run.rows){
    const observed=raw.check(r);
    if(observed.assistance)verified.set(r,observed.assistance);
    if(!profiles.has(r.p))profiles.set(r.p,[]);
    profiles.get(r.p).push(r);
    witnesses.add(r,observed);
   }
  }
 }
 raw.finish();witnesses.finish();
 const reference=profiles.get(0).filter(r=>r.width===1&&r.round===0).flatMap(r=>r.outputs);
 const all=[...profiles].sort(([a],[b])=>a-b).map(([p,rows])=>{
  assert(rows.every(r=>target.has(r.width)&&[0,1].includes(r.round)));
  const result=[...target.keys()].map(w=>measure(rows.filter(r=>r.width===w),round,reference,verified));
  return {p,result,...classify(rows,result)};
 });
 const quality=data.checks?.[0];
 assert(quality&&quality.graded>0,'missing quality evidence');
 for(const g of data.checks){
  for(const k of ['pass','graded','newPass','newTotal'])assert.equal(g[k],quality[k]);
  assert.deepEqual([...g.failed].sort(),[...quality.failed].sort());
  if(g.differences)assert.equal(g.differences.length,0);
 }
 return {folder,seed:round.seed,prompts:round.order.length,fresh:round.fresh,quality,all};
}
function render(a){
 const row=a.quality;
 return ['## '+a.folder,'','[原始记录](inference-sets/records/'+a.folder+'/RESULTS.md) · 随机种子 '+a.seed+'，'+a.prompts+' 题含 '+a.fresh+' 新题，严格通过 '+row.pass+'/'+row.graded+'，新题 '+row.newPass+'/'+row.newTotal+'。','',
 '|配置|1 路|2 路|4 路|8 路|16 路|双向达标档数|','|---|---:|---:|---:|---:|---:|---:|',
 ...a.all.map(({p,result,diagnostic})=>'|'+[p,...result.map(x=>x.tps.toFixed(2)),diagnostic?'仅诊断':result.filter(x=>x.both).length+'/5'].join('|')+'|'),
 '','|配置|1 路差额|2 路差额|4 路差额|8 路差额|16 路差额|','|---|---:|---:|---:|---:|---:|',
 ...a.all.map(({p,result})=>'|'+[p,...result.map(x=>x.gap.toFixed(2))].join('|')+'|')].join('\n');
}
if(require.main===module){
 const args=process.argv.slice(2);
 if(!args.length)throw Error('Provide one or more complete V2 INT16 record folders');
 for(const folder of args)console.log(render(evaluate(folder))+'\n');
}
module.exports={target,classify,measure,equalQuestions,evaluate,render};
