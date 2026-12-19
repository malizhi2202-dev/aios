// Pool by token and wall time, keeping the two executions of each question paired.
const fs=require('node:fs'), assert=require('node:assert/strict');
const read=name=>JSON.parse(fs.readFileSync(__dirname+'/'+name+'.json','utf8'));
const sum=a=>a.reduce((s,x)=>s+x,0);
const pct=(a,q)=>a.slice().sort((x,y)=>x-y)[Math.ceil(q*a.length)-1];
function group(name){
  const logs=[name,'reverse-'+name];
  const runs=logs.map(read);
  const all=runs.map(r=>r.all);
  const ms=logs.flatMap(log=>{
    const gaps=[];
    let input;
    for(const line of fs.readFileSync(__dirname+'/'+log+'.txt','utf8').split(/\r?\n/)){
      if(line.startsWith('request=')) input=JSON.parse(line.split(' ids=')[1]).length;
      if(line.startsWith('pos=')){
        const [,pos,v]=line.match(/^pos=(\d+) ms=([\d.]+)/);
        if(+pos>=input)gaps.push(+v);
      }
    }
    return gaps;
  });
  const times=runs.flatMap(r=>r.requests.map(q=>q.ttft));
  const seconds=sum(all.map(a=>a.decode_seconds));
  const ids=sum(all.map(a=>a.decode_steps));
  assert.equal(ids,ms.length);
  const weighted=k=>sum(all.map(a=>a[k]*a.decode_steps))/ids;
  return {ids,seconds,tps:ids/seconds,round_tps:all.map(r=>r.decode_tps),
    over10_5:runs.map(r=>r.requests.filter(q=>q.decode_tps>=10.5).length),
    over15:runs.map(r=>r.requests.filter(q=>q.decode_tps>=15).length),
    median_ttft:pct(times,.5),p95_ttft:pct(times,.95),p95_ms:pct(ms,.95),p99_ms:pct(ms,.99),
    late:ms.filter(v=>v>240).length,over300:ms.filter(v=>v>300).length,
    step_wait_ms:weighted('mean_wait_ms'),moe_ms:weighted('mean_moe_ms'),payload_mib:weighted('expert_read_mib_per_token'),
    peaks:runs.map(r=>r.peak_bytes/2**30),style:Object.fromEntries(Object.keys(runs[0].by_style).map(style=>{
      const rows=runs.map(r=>r.by_style[style]);
      return [style,sum(rows.map(r=>r.decode_steps))/sum(rows.map(r=>r.decode_seconds))];
    }))};
}
const control=group('control'),candidate=group('candidate');
const checks=['candidate-check','reverse-control-check','reverse-candidate-check','reverse-check'].map(read);
assert(checks.every(c=>c.requests===32));
console.log(JSON.stringify({control,candidate,gain_pct:(candidate.tps/control.tps-1)*100,
  changed:checks.map(c=>c.changed),faster:[checks[0].faster,checks[3].faster]},
  (_,v)=>typeof v==='number'?+v.toFixed(6):v,2));
