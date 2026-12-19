const assert = require('node:assert/strict');
const fs = require('node:fs');
const read = file => fs.readFileSync(__dirname + '/' + file,'utf8').trim();
const names = ['control','guided','fixed'];
const sets = names.map((name,index)=>{
  const stats = JSON.parse(read(name+'.json'));
  const lines = read(name+'.txt').split(/\r?\n/);
  assert(lines[0].includes('channel_mode='+(index?name:'off')+' '));
  assert(lines[0].includes('history=false'));
  assert.equal(stats.requests.length,32);
  if(index===1) assert(stats.all.switch_q4>0 && stats.all.switch_q8>0);
  const parse = (prefix,sep) => lines.filter(l=>l.startsWith(prefix)).map(l=>JSON.parse(l.split(sep)[1]));
  const inputs = parse('request=',' ids=');
  const outputs = parse('done=',' tokens=');
  const calibration = read('../0033-cpu-switch/control.txt').split(/\r?\n/).filter(l=>l.startsWith('request=')).slice(0,4).map(l=>l.split(' ids=')[1]);
  for (const ids of inputs) assert(!calibration.some(s=>JSON.stringify(JSON.parse(s))===JSON.stringify(ids)));
  return {stats,inputs,outputs};
});
const control=sets[0];
const summary={};
for (const [k,name] of names.entries()){
  const {stats,inputs,outputs}=sets[k];
  const a=stats.all;
  assert.deepEqual(inputs,control.inputs);
  const ids = f=>stats.requests.filter((r,i)=>f(r,control.stats.requests[i],i)).map(r=>+r.id);
  const change=(a,b)=>100*(a/b-1);
  summary[name]={
    tps:a.decode_tps, change_pct:change(a.decode_tps,control.stats.all.decode_tps),
    first_s:a.median_ttft_s, p95_ms:a.p95_ms, output:a.output,
    limited:32-a.eos, moe_ms:a.mean_moe_ms, wait_ms:a.mean_wait_ms,
    reads_MiB:a.expert_read_mib_per_token,
    switched_q4_pct:k?100*a.switch_q4/(a.switch_q4+a.switch_q8):null,
    same_ids:ids((r,b,i)=>JSON.stringify(outputs[i])===JSON.stringify(control.outputs[i])),
    faster:ids((r,b)=>r.decode_tps>b.decode_tps),
    at_least_12:ids(r=>r.decode_tps>=12),
    peak_GiB:stats.peak_bytes/(1024**3),
    stop_changes:ids((r,b)=>r.stop!==b.stop),
    styles:Object.fromEntries(Object.entries(stats.by_style).map(([k,s])=>[k,s.decode_tps]))
  };
}
const answers=control.stats.requests.map((r,i)=>({
  id:+r.id,prompt:r.prompt,limit:r.limit,
  ...Object.fromEntries(names.map((n,k)=>{
    const row=sets[k].stats.requests[i];
    assert.equal(row.prompt,r.prompt);
    const tokens=sets[k].outputs[i];
    let prefix=0;
    while(prefix<tokens.length && control.outputs[i][prefix]===tokens[prefix])prefix++;
    return [n,{text:row.text,stop:row.stop,prefix,output:row.output,tps:row.decode_tps}];
  }))
}));
console.log(JSON.stringify({summary,answers},(_,v)=>typeof v==='number'?+v.toFixed(5):v,2));
