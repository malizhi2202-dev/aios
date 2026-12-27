'use strict';
// Independent, offline check. Never executes programs from a report or trusts
// its printed peak rate. Validate trials against the original native streams.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {fields:sideKeys,checkAssist}=require('./qwen4-v2-assist.cjs');
function findStreams(dir){
 return fs.readdirSync(dir).filter(f=>/^w(1|2|4|8|16)(-[0-9]+[ab])?\.txt$/.test(f));
}
function parse(raw,file,programs,questions,evidence,inputById){
 const match=file.match(/^w(1|2|4|8|16)(?:-([0-9]+)([ab]))?\.txt$/);
 assert(match);
 const w=+match[1],separate=!!match[3],back=match[3]==='b',batches=questions.length/w;
 const lines=raw.trim().split(/\r?\n/);
 const meta=JSON.parse(lines.shift()),end=JSON.parse(lines.pop());
 assert.equal(end.status,0);assert(end.ms>0);
 assert.equal(meta.phases,1);assert.equal(meta.args[0],'output/qwen4-q4-v1');
 assert.equal(meta.args[1],'docs/benchmark/inference-sets/records/0066-q8-hot/routes.tsv');
 assert.equal(meta.args[2],'models/qwen4-parts');
 assert.equal(meta.args[5],String(w));assert.equal(meta.args[6],'0');
 assert.equal(meta.args[7],'3');assert.equal(meta.args[8],String(+(w>=8)));
 assert.equal(meta.args.length,10);
 assert.match(meta.exe,/^output\/(?:aios-lab-\d+-q4|aios-v2-q4-device|aios-v2-q4-accelerated\/[0-9a-f]{20})\/aios-v2\.exe$/);
 assert.match(meta.sha,/^[a-f0-9]{64}$/);assert.equal(meta.sha,programs[meta.exe],'wrong frozen binary');
 const [header,...trials]=lines.join('\n').split(/^trial=/m);
 assert.match(header,/^adapter=NVIDIA GeForce RTX 5070 Laptop GPU dedicated_MiB=\d+$/m);
 assert.match(header,/^(int16_group=32\b|native16=1$)/m);
 const order=[...(match[2]||'00')];if(back)order.reverse();
 assert.equal(trials.length,order.length*batches);
 const inputs=meta.input.trim().split(/\r?\n/);
 assert.equal(inputs.length,trials.length*w);
 assert.equal(meta.args[9],order.map(k=>k.repeat(batches)).join(''));
 for(const [i,block] of trials.entries()){
  const round=separate?+back:Math.floor(i/batches);
  const batch=round?batches-1-(i%batches):i%batches;
  const p=Number(order[Math.floor(i/batches)]),key=[w,p,round,batch].join('/');
  const numbers=Object.fromEntries([...('trial='+block).matchAll(/\b([a-zA-Z_]\w*)=(\d+(?:\.\d+)?)(?=\s|$)/g)].map(a=>[a[1],Number(a[2])]));
  assert.equal(numbers.trial,i);assert.equal(numbers.precision,0);
  assert.equal(numbers.width,w);
  if(separate)assert.equal(numbers.policy,p);
  const done=[...block.matchAll(/^done=(\d+) tokens=(\[.*\])$/gm)];
  const ready=[...block.matchAll(/^lane=(\d+) ready_ms=(\[.*\])$/gm)];
  assert.equal(done.length,w);assert.equal(ready.length,w);
  const outputs=[],times=[];
  for(let j=0;j<w;j++){
   const q=questions[w*batch+j],parts=inputs[w*i+j].split(' ').map(Number);
   const [lane,cap,test,n,...tokens]=parts;
   assert.equal(lane,j);assert.equal(cap,q.limit);assert.equal(test,0);
   assert.equal(n,tokens.length);assert(n>0&&n+cap<=129);
   assert(tokens.every(x=>Number.isInteger(x)&&x>=0&&x<248320));
   if(inputById.has(q.id))assert.deepEqual(tokens,inputById.get(q.id),'per-request input changed');
   else inputById.set(q.id,tokens);
   assert.equal(+done[j][1],j);assert.equal(+ready[j][1],j);
   outputs.push({id:q.id,ids:JSON.parse(done[j][2])});times.push(JSON.parse(ready[j][2]));
  }
  assert(!evidence.has(key),'duplicate raw trial '+key);
  const digest=block.match(/\bdigest=([0-9a-f]{16})\b/)?.[1];
  const serial=block.match(/\bserial=([0-9a-f]{16})\b/)?.[1];
  const requests=[...block.matchAll(/^request=(\d+) routeHash=([0-9a-f]{16}) visits=(\d+)$/gm)];
  let fingerprints;
  if(serial!==undefined||requests.length||numbers.groupLimit!==undefined){
   assert(serial&&digest&&[8,16].includes(numbers.groupLimit),'incomplete route audit');
   assert.equal(requests.length,w);
   fingerprints=requests.map((m,j)=>{
    assert.equal(+m[1],j);
    const prompt=inputById.get(outputs[j].id);
    assert.equal(+m[3],320*(prompt.length+outputs[j].ids.length-1),'invalid expert visit count');
    return m[2];
   });
  }
  const assistance=checkAssist(meta.exe,header,numbers,times,outputs.map(o=>inputById.get(o.id).length));
  evidence.set(key,{numbers,outputs,times,digest,serial,fingerprints,assistance});
 }
}
function verifyRaw(dir,programs,round){
 const evidence=new Map(),inputById=new Map();
 const files=findStreams(dir);assert(files.length);
 for(const file of files)parse(fs.readFileSync(path.join(dir,file),'utf8'),file,programs,round.order,evidence,inputById);
 assert.equal(inputById.size,round.order.length);
 assert.equal(new Set([...inputById.values()].map(a=>a.join(' '))).size,inputById.size,'duplicate tokenized requests');
 return {
  check(row){
   const key=[row.width,row.p,row.round,row.batch].join('/');
   const real=evidence.get(key);assert(real,'missing raw trial '+key);
   for(const k of ['steps','decode_ms','first_ms','setup_ms','q4_router','q4_output','helpers','shared','phases','precision','host_slots','slotTransfers','local_budget','local_after','reads','hits','requests','copies','decode_cpu_ms','peak_MiB']){
    assert(Number.isFinite(real.numbers[k]),'missing field '+k);
    assert.equal(row[k],real.numbers[k],key+' '+k);
   }
   for(const k of ['clocked','audited','resGraph','cacheFills','cacheHits','cacheBypass','dispatchLists']){
    if(real.numbers[k]!==undefined||row[k]!==undefined)assert.equal(row[k],real.numbers[k],key+' '+k);
   }
   if(real.assistance)for(const k of sideKeys)assert.equal(row[k],real.numbers[k],key+" "+k);
   else for(const k of ['assist','sideJobs','sideReads','preAssist'])assert.equal(row[k],undefined,k);
   assert.equal(row.digest,real.digest);
   if(row.serialHash!==undefined)assert.equal(row.serialHash,real.serial);
   assert.equal(row.groupLimit,real.numbers.groupLimit);
   assert.deepEqual(row.fingerprints,real.fingerprints);
   assert.deepEqual(row.outputs.map(({id,ids})=>({id,ids})),real.outputs);
   assert.deepEqual(row.times,real.times);
   evidence.delete(key);
   return real;
  },
  finish(){assert.equal(evidence.size,0,'unreported native trials');}
 };
}
// Original programs digest the stream in GPU dispatch order. Newer ones
// also witness every request separately. To join both formats we require
// a trial with the old grouping AND the new per-request audit.
function routeBook(){
 const requests=new Map(),trials=new Map();
 function same(map,key,value){
  if(map.has(key))assert.equal(map.get(key),value,'routing digest changed '+key);
  else map.set(key,value);
 }
 return {
  add(r,real){
   if(!real.digest||(r.resGraph&&!r.audited))return;
   const key=[r.width,r.round,r.batch].join('/');
   if(!trials.has(key))trials.set(key,new Map());
   const group=trials.get(key);
   if(real.serial===undefined){
    same(group,'legacy',real.digest);
    return;
   }
   same(group,'joined',real.digest);
   same(group,r.width<=8||r.groupLimit===8?'split':'full',real.serial);
   assert.equal(real.fingerprints.length,r.width);
   for(const [j,h] of real.fingerprints.entries())same(requests,r.outputs[j].id,h);
  },
  finish(){
   for(const g of trials.values())if(g.has('legacy')&&g.has('joined')){
    assert(g.has('split'),'missing matching split trial');
    assert.equal(g.get('legacy'),g.get('split'),'legacy serial route changed');
   }
  }
 };
}
// Attribute the observed time by active lanes. A step ends when its final
// active lane is ready. Native decode_ms remains the only throughput clock.
function timeline(r){
 const cycles=Math.max(...r.times.map(a=>a.length-1));
 assert.equal(r.times.length,r.width);
 assert(Number.isFinite(r.first_ms)&&r.first_ms>=0&&Number.isFinite(r.decode_ms)&&r.decode_ms>=0);
 for(const a of r.times){
  assert(a.length>0&&a.every((t,i)=>Number.isFinite(t)&&t>=0&&(!i||t>a[i-1])));
  assert(a[0]<=r.first_ms+.01);
 }
 let prev=r.first_ms;
 const steps=[];
 for(let index=1;index<=cycles;index++){
  const values=r.times.filter(a=>a.length>index).map(a=>a[index]);
  assert(values.every(t=>t>prev),'overlapping decode waves');
  const next=Math.max(...values);
  steps.push({active:values.length,ms:next-prev});prev=next;
 }
 const slack=r.decode_ms-(prev-r.first_ms);
 // The host resets counters and samples CPU time between first_ms and
 // starting the decode timer. Only rounding/housekeeping may be outside it.
 assert(Math.abs(slack)<=Math.max(1,r.decode_ms*.001),'ready timeline contradicts decode_ms');
 assert.equal(steps.reduce((n,r)=>n+r.active,0),r.steps);
 return {steps,slack};
}
function occupancy(rows){
 const bins=new Map();let slack=0,ms=0;
 for(const r of rows){
  const t=timeline(r);slack+=t.slack;ms+=r.decode_ms;
  for(const {active,ms:elapsed} of t.steps){
   const range=bins.get(active)??{active,cycles:0,tokens:0,ms:0};
   range.cycles++;range.tokens+=active;range.ms+=elapsed;
   bins.set(active,range);
  }
 }
 return {slack,ms,bins:[...bins.values()].sort((a,b)=>b.active-a.active)};
}
module.exports={parse,verifyRaw,routeBook,timeline,occupancy};
