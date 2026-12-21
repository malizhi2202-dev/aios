// Compare step times only when the MTP step shape is identical.
// The first use of each proposal slot may have to allocate its snapshot.
const fs=require('fs'),assert=require('node:assert/strict');
const read=file=>fs.readFileSync(__dirname+'/'+file,'utf8');
const runs=JSON.parse(read('round4.json'));
const steps=r=>read(r.tag+'.txt').split(/\r?\n/).filter(l=>l.startsWith('wave=')).map((line,j)=>{
  const records=Array.from(line.matchAll(/\(([\d.]+), 1, (\d+), (\d+)\)/g),
    ([,time,extra,kept])=>({time:+time,extra:+extra,kept:+kept}));
  const first=records.shift();
  assert.ok(Math.abs(first.time-r.rows[j].first*1000)<0.001);
  assert.ok(Math.abs(records.reduce((n,s)=>n+s.time,0)-1000*r.rows[j].dt)<0.001);
  return records;
});
const shape=trials=>trials.map(steps=>steps.map(s=>[s.extra,s.kept]));
const logs=runs.map(steps);
assert.deepEqual(runs.map(r=>r.skip),[false,true,true,false]);
for(const data of logs)assert.deepEqual(shape(data),shape(logs[0]));
const all=[];
for(const [id,series] of logs[0].entries()){
  let peak=0;
  for(const [step,{extra,kept}] of series.entries()){
    const mean=(i,j)=>(logs[i][id][step].time+logs[j][id][step].time)/2;
    const group=extra>peak?'newDepth':extra?'reuse':'noDraft';
    all.push({id,step,extra,kept,group,added:Math.max(extra-peak,0),off:mean(0,3),on:mean(1,2)});
    peak=Math.max(peak,extra);
  }
}
const sum=(a,k)=>a.reduce((n,r)=>n+r[k],0);
const round=x=>+x.toFixed(6);
function summarize(rows){
  const n=rows.length;
  const avg=k=>n?round(sum(rows,k)/n):null;
  const quantile=k=>n?round(rows.map(r=>r[k]).sort((a,b)=>a-b)[Math.ceil(n*0.95)-1]):null;
  return {steps:n,newSlots:sum(rows,'added'),meanOff:avg('off'),meanOn:avg('on'),
    p95Off:quantile('off'),p95On:quantile('on'),totalChangeMs:round(sum(rows,'on')-sum(rows,'off'))};
}
const groups=Object.fromEntries(['newDepth','reuse','noDraft'].map(k=>[k,summarize(all.filter(r=>r.group===k))]));
console.log(JSON.stringify({groups,overall:summarize(all),all},null,2));
