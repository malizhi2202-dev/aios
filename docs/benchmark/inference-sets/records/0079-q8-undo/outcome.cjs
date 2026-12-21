const assert=require('node:assert/strict'),fs=require('node:fs');
const load=f=>JSON.parse(fs.readFileSync(__dirname+'/'+f+'.json','utf8'));
const s=load('summary'),base=load('core'),skip=load('skip');
const runs=load('round4');
const sum=(a,k)=>a.reduce((n,x)=>n+x[k],0);
const round=x=>+x.toFixed(6);
const pct=(a,b)=>round((b/a-1)*100);
function stats(rows){
  const first=sum(rows,'first'),dt=sum(rows,'dt'),gen=sum(rows,'gen');
  return {first:round(first/rows.length),decode:round(gen/dt),full:round((gen+rows.length)/(first+dt))};
}
function compare(a,b){
  const off=stats(a),on=stats(b);
  return {off,on,deltaPct:Object.fromEntries(Object.keys(off).map(k=>[k,pct(off[k],on[k])]))};
}
const pairs=[[0,1],[3,2]].map(([a,b])=>compare(runs[a].rows,runs[b].rows));
const a=[...runs[0].rows,...runs[3].rows],b=[...runs[1].rows,...runs[2].rows];
const byId=runs[0].rows.map(({id})=>({id,...compare(a.filter(x=>x.id===id),b.filter(x=>x.id===id))}));
for(const [i,trial] of base.trials.entries())for(const [j,row] of trial.entries()){
  const other=skip.trials[i][j];
  for(const k of ['id','input','limit','tokens','rejected'])assert.equal(row[k],other[k]);
  for(const p of ['pre','gen'])for(const k of ['calls','rows'])assert.equal(row[p][k],other[p][k]);
  assert.equal(other.gen.snapshots,row.gen.snapshots);
  assert.ok(row.pre.snapshots>0);
  assert.equal(other.pre.snapshots,0);
  assert.equal(other.pre.ms.save,0);
}
const rejected=sum(base.trials[0],'rejected');
assert.ok(rejected>0);
const overall=compare(a,b);
assert.ok(Math.abs(s.deltaPct.overall-overall.deltaPct.decode)<.0001);
console.log(JSON.stringify({overall,pairs,rejected,withoutFirst:compare(a.filter(r=>r.id),b.filter(r=>r.id)),
  slowerFirst:byId.filter(x=>x.deltaPct.first>0).map(x=>x.id),slowerDecode:byId.filter(x=>x.deltaPct.decode<0).map(x=>x.id),byId},null,2));
