// Post-hoc influence analysis. Retain the full results and omit the same ID on both sides.
const fs=require('node:fs'),assert=require('node:assert/strict');
const read=f=>JSON.parse(fs.readFileSync(__dirname+'/'+f+'.json','utf8'));
const runs=[...read('round4'),read('warm1'),read('warm2')];
const warm=read('warm');
const groups=[[3,2],[4,5]];
assert.ok(warm.pairs.slice(1).every(p=>p.comparable));
const ids=runs[0].rows.filter(x=>x.limit===256).map(x=>x.id);
assert.equal(ids.length,8);
const round=n=>+n.toFixed(6);
const sum=(a,f)=>a.reduce((s,x)=>s+f(x),0);
function compare(pairs,omit=null){
  const arm=k=>{
    const rows=pairs.flatMap(pair=>runs[pair[k]].rows.filter(x=>x.limit===256&&x.id!==omit));
    const tokens=sum(rows,x=>x.gen);
    assert.equal(tokens,pairs.length*255*(omit===null?8:7));
    return {tokens,decode:tokens/sum(rows,x=>x.dt),linear:sum(rows,x=>x.gen_core.lin_in)/tokens/1e6};
  };
  const a=arm(0),d=arm(1);
  return {omit,tokens:a.tokens,A:round(a.decode),D:round(d.decode),
    pct:round(100*(d.decode/a.decode-1)),linearPct:round(100*(d.linear/a.linear-1))};
}
const cases=[...groups.map(p=>[p]),groups].map(pairs=>({
  pairs,all:compare(pairs),dropOne:ids.map(id=>compare(pairs,id))}));
// warm.cjs reports changes after rounding each arm to 6 decimal places.
for(const [i,r] of cases.slice(0,2).entries()){
  const [a,d]=groups[i];
  assert.equal(r.all.A,warm.observations[a].long.decode);
  assert.equal(r.all.D,warm.observations[d].long.decode);
  assert.equal(round(100*(r.all.D/r.all.A-1)),warm.pairs[i+1].longPct);
}
console.log(JSON.stringify(cases,null,2));
