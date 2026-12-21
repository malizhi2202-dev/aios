// Export the 40 per-layer maxima separately from the process peak in GiB.
const fs=require('node:fs'),assert=require('node:assert/strict');
const read=name=>fs.readFileSync(__dirname+'/'+name,'utf8');
const runs=JSON.parse(read('round4.json'));
const plan=JSON.parse(read('plan.json'));
const sum=xs=>xs.reduce((a,b)=>a+b,0);
const records=runs.map(r=>{
  const line=read(r.tag+'.txt').split(/\r?\n/).find(s=>s.startsWith('cpu_limits='));
  let slots=null;
  if(line){
    const [limits,peak]=line.slice('cpu_limits='.length).split(' peak_slots=').map(s=>JSON.parse(s));
    assert.deepEqual(limits,plan.slots);
    assert.deepEqual(peak,limits);
    slots=peak;
  }
  assert.equal(!!line,r.tag.includes('layer'));
  const misses=stage=>sum(r.rows.map(row=>row[stage+'_miss']));
  assert.equal(misses('pre')+misses('gen'),r.misses);
  return {tag:r.tag,peakGiB:r.peak,slots,pre:misses('pre'),gen:misses('gen'),total:r.misses};
});
const changePct={};
for(const k of ['pre','gen','total']){
  assert.equal(records[0][k],records[3][k]);
  assert.equal(records[1][k],records[2][k]);
  changePct[k]=100*(records[1][k]/records[0][k]-1);
}
const perRequest=runs[0].rows.map((a,i)=>{
  const b=runs[1].rows[i];
  assert.equal(a.id,b.id);
  return {id:a.id,pre:b.pre_miss-a.pre_miss,gen:b.gen_miss-a.gen_miss};
});
console.log(JSON.stringify({records,changePct,perRequest},null,2));
