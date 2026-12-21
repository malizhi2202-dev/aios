// All "core" values except counts are ns. Existing phase values are ms.
// The GPU head invocation is inside head. Hot and cold waits are inside MoE.
const fs=require('node:fs'),assert=require('node:assert/strict');
const read=f=>fs.readFileSync(__dirname+'/'+f,'utf8');
const runs=JSON.parse(read('round4.json'));
const skip=process.argv.includes('--skip');
const timed=runs.filter(r=>r.timed&&r.skip===skip);
assert.equal(timed.length,2);
const keys=['ple','mix_att','mix_ffn','lin_in','lin_out','prep','state','save','full_in','full_out','kv','rollback'];
const combined={projections:['lin_in','lin_out','full_in','full_out'],mix:['mix_att','mix_ffn'],linear:['lin_in','lin_out','prep','state','save'],full:['full_in','full_out','kv']};
const round=n=>+n.toFixed(6);
const sum=a=>a.reduce((x,y)=>x+y,0);
function rowStats(r){
  const log=read(r.tag+'.txt');
  const lengths=Array.from(log.matchAll(/^done=(\d+) input=(\d+)/gm),([,id,len],i)=>{assert.equal(+id,i);return +len});
  const steps=log.split(/\r?\n/).filter(l=>l.startsWith('wave='));
  assert.equal(lengths.length,r.rows.length);
  return r.rows.map((row,i)=>{
    const input=lengths[i],pre=row.pre_core,gen=row.gen_core;
    assert.equal(pre.rows,input-16);
    assert.equal(pre.calls,Math.ceil((pre.rows-1)/5)+1);
    assert.equal(pre.rollback,0);
    const forward=Array.from(steps[i].matchAll(/\(([\d.]+), 1, (\d+), (\d+)\)/g),m=>m.slice(1).map(Number));
    assert.equal(forward.length,1+gen.calls);
    assert.deepEqual(forward[0].slice(1),[0,0]);
    assert.equal(sum(forward.map(([_,extra])=>1+extra))-1,gen.rows);
    const rejected=sum(forward.map(([_,extra,kept])=>extra-kept));
    assert.equal(rejected,gen.rows-row.gen);
    const result={id:row.id,input,limit:row.limit,tokens:row.gen,rejected};
    for(const phase of ['pre','gen']){
      const c=row[phase+'_core'],get=k=>row[phase+'_'+k];
      const ms=Object.fromEntries(keys.map(k=>[k,c[k]/1e6]));
      const total=(phase==='pre'?row.first:row.dt)*1000;
      for(const k of ['moe','head','draft'])ms[k]=get(k);
      const other=total-sum(Object.values(ms));
      assert.ok(other>=-0.001,'overlap '+phase+' '+row.id+' '+other);
      const nested={head_dx:c.head_dx/1e6,coldWait:get('wait'),hotWait:get('hot'),hit:get('hit_ms'),coldCompute:get('cold_ms'),dense:get('dense_ms')};
      assert.ok(nested.head_dx<=ms.head+0.00001);
      assert.ok(sum(Object.entries(nested).filter(([k])=>k!=='head_dx').map(([,v])=>v))<=ms.moe+0.001);
      result[phase]={ms:{...ms,other,total},nested,calls:c.calls,rows:c.rows,snapshots:c.snapshots};
    }
    return result;
  });
}
const trials=timed.map(rowStats);
for(const [i,first] of trials[0].entries()){
  const second=trials[1][i];
  for(const k of ['id','input','tokens','limit','rejected'])assert.equal(first[k],second[k]);
  for(const p of ['pre','gen'])for(const k of ['calls','rows','snapshots'])assert.equal(first[p][k],second[p][k]);
}
function breakdown(rows,phase){
  const scale=phase==='pre'?rows.length:sum(rows.map(r=>r.tokens));
  const sub=rows.map(r=>r[phase]);
  const group=k=>Object.fromEntries(Object.keys(sub[0][k]).map(name=>[name,round(sum(sub.map(r=>r[k][name]))/scale)]));
  const ms=group('ms'),nested=group('nested');
  const totals=Object.fromEntries(['calls','rows','snapshots'].map(k=>[k,sum(sub.map(r=>r[k]))]));
  const categories=Object.fromEntries(Object.entries(combined).map(([k,names])=>[k,round(sum(names.map(n=>ms[n])))]));
  const pct=Object.fromEntries(Object.entries({...ms,...categories,...nested}).map(([k,n])=>[k,round(n*100/ms.total)]));
  return {unit:phase==='pre'?'ms/request':'ms/decoded token',scale,totals,ms,nested,categories,pct};
}
const both=rows=>({pre:breakdown(rows,'pre'),gen:breakdown(rows,'gen')});
const all=trials.flat();
const result={overall:both(all),byTrial:trials.map(both),withoutFirst:both(all.filter(r=>r.id!==0)),
  limits:[16,32].map(n=>({n,...both(all.filter(r=>r.limit===n))})),trials};
console.log(JSON.stringify(result,null,2));
