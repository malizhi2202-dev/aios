// Rebuild after summary.cjs and replay.cjs --check in both replay directories.
const fs=require('node:fs'),assert=require('node:assert/strict');
const read=f=>fs.readFileSync(__dirname+'/'+f,'utf8');
const load=f=>JSON.parse(read(f+'.json'));
const runs=load('round4'),old=load('../0081-q8-combined/round8');
const repeat='../0082-q8-ple-repeat/';
const replays=[load('replay'),load(repeat+'replay')];
const round=x=>+x.toFixed(6);
const sum=(xs,f)=>xs.reduce((a,x)=>a+f(x),0);
function split(xs,p){
  const count=p==='gen'?sum(xs,x=>x.gen):xs.length;
  const units=k=>sum(xs,x=>x[p+'_ple'][k]);
  const ms=v=>round(v/count/1e6);
  const all=sum(xs,x=>x[p+'_core'].ple);
  const parts=['lookup_ns','key_ns','value_ns','post_ns','overhead_ns'];
  assert.equal(all,sum(parts,units));
  const accesses=units('access_ns'),reads=units('reads'),slow=units('slow');
  const positions=units('positions');
  assert.equal(reads,16*positions);
  return {requests:xs.length,count,positions,reads,logicalBytes:256*reads,slow,
    slowPct:round(100*slow/reads),slowAccessTimePct:round(100*units('slow_ns')/accesses),
    maxAccessMs:round(Math.max(...xs.map(x=>x[p+'_ple'].max_ns))/1e6),
    accessUsPerPosition:round(accesses/1e3/positions),
    ms:{ple:ms(all),access:ms(accesses),slow:ms(units('slow_ns')),
      lookupOther:ms(units('lookup_ns')-accesses),
      ...Object.fromEntries(parts.map(k=>[k.slice(0,-3),ms(units(k))]))}};
}
function metrics(xs){
  const gen=sum(xs,x=>x.gen),dt=sum(xs,x=>x.dt),first=sum(xs,x=>x.first);
  const tokenMs=f=>round(sum(xs,f)/gen);
  return {decode:round(gen/dt),withInput:round((gen+xs.length)/(dt+first)),
    firstMs:round(first*1000/xs.length),preHotMs:round(sum(xs,x=>x.pre_hot)/xs.length),
    ms:{total:round(1000*dt/gen),linear:tokenMs(x=>x.gen_core.lin_in/1e6),
      moe:tokenMs(x=>x.gen_moe),coldWait:tokenMs(x=>x.gen_wait),hotWait:tokenMs(x=>x.gen_hot)},
    pre:split(xs,'pre'),gen:split(xs,'gen')};
}
function individual(xs){
  return xs.map(x=>({id:x.id,limit:x.limit,...metrics([x])}));
}
function sample(r,prefix=''){
  const data=read(prefix+r.tag+'.csv').trim().split(/\r?\n/).map(x=>x.split(',')[0]);
  const gaps=data.slice(1).map((t,i)=>({start:data[i],end:t,ms:Date.parse(t)-Date.parse(data[i])}));
  assert.ok(gaps.every(g=>Number.isFinite(g.ms)));
  const steps=read(prefix+r.tag+'.txt').split(/\r?\n/).filter(l=>l.startsWith('wave='));
  const longest=steps.map((line,id)=>{
    const ms=Array.from(line.matchAll(/\(([\d.]+), 1, \d+, \d+\)/g),m=>Number(m[1]));
    assert.equal(ms.length,r.rows[id].gen_core.calls+1);
    assert.ok(Math.abs(sum(ms.slice(1),v=>v)-1000*r.rows[id].dt)<0.01);
    const focus=id===29&&r.tag.endsWith('-replay')?{step30to49Ms:round(sum(ms.slice(30,50),x=>x))}:{};
    return {id,ms:round(Math.max(...ms.slice(1))),...focus};
  });
  return {samples:data.length,maxGap:gaps.sort((a,b)=>b.ms-a.ms)[0],
    longest:longest.sort((a,b)=>b.ms-a.ms)[0],step29:longest.find(x=>x.id===29)};
}
function analyze(r,prefix=''){
  const byId=individual(r.rows);
  const top=byId.slice().sort((a,b)=>b.gen.accessUsPerPosition-a.gen.accessUsPerPosition).slice(0,5);
  return {tag:r.tag,wall:r.wall,telemetry:sample(r,prefix),all:metrics(r.rows),
    cap256:metrics(r.rows.filter(x=>x.limit===256)),topAccessIds:top.map(x=>x.id),byId};
}
for(const script of ['run','check','replay'])assert.equal(read(script+'.cjs'),read(repeat+script+'.cjs'));
const replay=replays.map((r,i)=>analyze(r,i?repeat:''));
const history=old.map(r=>{
  const row=r.rows[29];
  assert.equal(row.gen,255);
  return {tag:r.tag,decode:round(row.gen/row.dt),pleMs:round(row.gen_core.ple/1e6/row.gen)};
});
const trials=runs.map(r=>analyze(r));
const shape=r=>read(r.tag+'.txt').split(/\r?\n/).filter(l=>l.startsWith('wave=')).map(l=>
  Array.from(l.matchAll(/\(([\d.]+), 1, (\d+), (\d+)\)/g),m=>m.slice(2)));
const reference=shape(runs[0]);
for(const r of runs.slice(1))assert.deepEqual(shape(r),reference);
const arms={};
for (const [name,idx] of [['A',[0,3]],['D',[1,2]]]){
  const xs=idx.flatMap(i=>runs[i].rows);
  arms[name]={all:metrics(xs),cap16:metrics(xs.filter(x=>x.limit===16)),
    cap256:metrics(xs.filter(x=>x.limit===256))};
}
const long=runs[0].rows.filter(x=>x.limit===256).map(({id,gen})=>{
  const group=(i,j)=>metrics([runs[i].rows[id],runs[j].rows[id]]);
  const a=group(0,3),d=group(1,2);
  const delta=(m,n)=>round(n-m);
  return {id,gen,A:a.decode,D:d.decode,pct:round(100*(d.decode/a.decode-1)),
    deltaMs:{total:delta(a.ms.total,d.ms.total),linear:delta(a.ms.linear,d.ms.linear),
      ple:delta(a.gen.ms.ple,d.gen.ms.ple),access:delta(a.gen.ms.access,d.gen.ms.access),
      moe:delta(a.ms.moe,d.ms.moe),coldWait:delta(a.ms.coldWait,d.ms.coldWait),
      hotWait:delta(a.ms.hotWait,d.ms.hotWait)}};
});
assert.equal(long.length,8);
console.log(JSON.stringify({history,replay,trials,arms,long},null,2));
