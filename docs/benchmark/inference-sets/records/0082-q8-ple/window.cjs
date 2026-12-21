// Supplementary diagnosis. Estimate wall time of each step by anchoring the
// end of the run to the final GPU sample. No host/device synchronization.
const fs=require('node:fs'),assert=require('node:assert/strict');
const dir=__dirname+'/../0081-q8-combined/';
const read=f=>fs.readFileSync(dir+f,'utf8');
const runs=JSON.parse(read('round8.json'));
const sum=a=>a.reduce((x,y)=>x+y,0),round=x=>+x.toFixed(4);
function inspect(r){
  const x=r.rows[29];
  const line=read(r.tag+'.txt').split(/\r?\n/).find(l=>l.startsWith('wave=29 '));
  const data=read(r.tag+'.csv').trim().split(/\r?\n/).map(l=>l.split(','));
  const end=Date.parse(data.at(-1)[0])-1000*sum(r.rows.slice(30).map(t=>t.first+t.dt));
  const start=end-1000*x.dt;
  const points=data.map(([stamp,gpu,mib,power])=>({stamp,gpu:+gpu,mib:+mib,power:+power,t:Date.parse(stamp)-start}));
  let elapsed=0;
  const steps=Array.from(line.matchAll(/\(([\d.]+), 1, (\d+), (\d+)\)/g)).slice(1).map(([_,ms,d,k],i)=>{
    const offset=elapsed;
    elapsed+=Number(ms);
    return {step:i+1,ms:round(+ms),start:round(offset),end:round(elapsed),proposed:+d,kept:+k};
  });
  assert.ok(Math.abs(elapsed-1000*x.dt)<0.01);
  assert.equal(sum(steps.map(s=>1+s.kept)),x.gen);
  // Interior window avoids the first and last two seconds of approximate alignment.
  const window=points.filter(s=>s.t>=2000&&s.t<elapsed-2000);
  assert.ok(window.length&&window.every(p=>p.gpu>=0&&p.gpu<=100&&p.mib>0&&p.power>0));
  const zeros=window.filter(p=>p.gpu===0).map(p=>p.stamp);
  const gaps=window.slice(1).map((p,i)=>p.t-window[i].t);
  return {tag:r.tag,steps,interior:{samples:window.length,maxGapMs:Math.max(...gaps),zeros,
    minPowerW:Math.min(...window.map(p=>p.power)),minMiB:Math.min(...window.map(p=>p.mib)),
    maxMiB:Math.max(...window.map(p=>p.mib))}};
}
const results=runs.map(inspect);
const a=results[3],b=results[4];
assert.ok(a.tag.endsWith('both1')&&b.tag.endsWith('both2'));
assert.equal(a.steps.length,b.steps.length);
const delta=a.steps.map((s,i)=>{
  const other=b.steps[i];
  for(const k of ['proposed','kept'])assert.equal(s[k],other[k]);
  return {step:s.step,extraMs:round(s.ms-other.ms)};
});
const extraMs=round(1000*(runs[3].rows[29].dt-runs[4].rows[29].dt));
assert.ok(Math.abs(sum(delta.map(x=>x.extraMs))-extraMs)<0.01);
const ranked=delta.slice().sort((x,y)=>y.extraMs-x.extraMs);
const top10Ms=round(sum(ranked.slice(0,10).map(x=>x.extraMs)));
const windows=[5,10,20,30].map(n=>{
  const blocks=delta.slice(n-1).map((x,i)=>{
    const ms=sum(delta.slice(i,i+n).map(s=>s.extraMs));
    return {n,from:i+1,to:i+n,extraMs:round(ms),pct:round(100*ms/extraMs),
      E1start:a.steps[i].start,E1end:a.steps[i+n-1].end};
  });
  return blocks.sort((x,y)=>y.extraMs-x.extraMs)[0];
});
console.log(JSON.stringify({extraMs,top10Ms,windows,ranked,results},null,2));
