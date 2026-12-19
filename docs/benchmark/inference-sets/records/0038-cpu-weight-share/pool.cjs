const assert=require('node:assert/strict');
const first=require('./comparison.json').find(r=>r.width===8);
const [second]=require('./reverse.json');
assert.deepEqual(first.mismatch,[]);
assert.deepEqual(second.mismatch,[]);
const combined=first.runs.map(({summary:a,rows},i)=>{
 const {summary:b,rows:other}=second.runs[i];
 assert.equal(a.mode,b.mode);
 assert.equal(a.width,b.width);
 for(const [j,row] of rows.entries()){
  assert.deepEqual(row.ids,other[j].ids);
  assert.deepEqual(row.tokens,other[j].tokens);
  assert.equal(row.stop,other[j].stop);
 }
 const rate=(a.decoded+b.decoded)/(a.sec+b.sec);
 return {mode:a.mode,first:a.tps,second:b.tps,rate,peak:Math.max(a.peakGiB,b.peakGiB),
    meanWait:(a.waitMs+b.waitMs)/2,meanHead:(a.headMs+b.headMs)/2,meanMoE:(a.moeMs+b.moeMs)/2};
});
for(const row of combined)row.pct=100*(row.rate/combined[0].rate-1);
console.log(JSON.stringify(combined,null,2));
