// Post-hoc diagnostic only. Never replace the all-request score.
const fs=require('node:fs'),assert=require('node:assert/strict');
const read=f=>fs.readFileSync(__dirname+'/'+f,'utf8');
const rounds=JSON.parse(read('round4.json'));
const sum=(a,k)=>a.reduce((s,x)=>s+x[k],0);
const rate=a=>sum(a,'gen')/sum(a,'dt');
const affected=x=>x.id===14 || x.id===15;
const paired=(a,b)=>{
  const all=a.rows.map((x,i)=>{
    const y=b.rows[i];
    assert.equal(x.id,y.id);assert.equal(x.gen,y.gen);
    return {id:x.id,delta:y.dt-x.dt,speedPct:100*(x.dt/y.dt-1)};
  });
  const speeds=all.map(x=>x.speedPct).sort((x,y)=>x-y);
  return {wallDeltaDecodeS:sum(all,'delta'),twoDeltaS:sum(all.filter(affected),'delta'),
    medianPct:(speeds[15]+speeds[16])/2,wins:speeds.filter(x=>x>0).length,
    biggestDelays:all.sort((x,y)=>y.delta-x.delta).slice(0,3)};
};
const trials=rounds.map(r=>{
  const peaks=read(r.tag+'.txt').split(/\r?\n/).filter(l=>l.startsWith('peak_bytes='));
  assert.equal(peaks.length,32);
  const delta=(i,key)=>Number(peaks[i].split(key+'=')[1].split(' ')[0])-Number(peaks[i-1].split(key+'=')[1].split(' ')[0]);
  const times=r.rows.filter(affected).map(x=>({id:x.id,gen:x.gen,pre:x.first,decode:x.dt,
    wholeRequestCpuSec:delta(x.id,'cpu_ms')/1000,faults:delta(x.id,'faults'),
    coldSingleMs:x.gen_single_ms,moeMs:x.gen_moe,headMs:x.gen_head,draftMs:x.gen_draft}));
  return {tag:r.tag,times,all:rate(r.rows),other30:rate(r.rows.filter(x=>!affected(x)))};
});
console.log(JSON.stringify({trials,forward:paired(rounds[0],rounds[1]),reverse:paired(rounds[3],rounds[2])},null,2));
