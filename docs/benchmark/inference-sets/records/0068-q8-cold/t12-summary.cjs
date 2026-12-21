const fs=require('node:fs'),assert=require('node:assert/strict'),dir=__dirname+'/';
const read=f=>fs.readFileSync(dir+f,'utf8').trim();
const old=JSON.parse(read('threads.json')).filter(r=>r.tag.includes('-t12'));
const runs=JSON.parse(read('t12.json'));
assert.equal(old.length,2);assert.equal(runs.length,4);
const trace=t=>read(t+'.txt').split(/\r?\n/).filter(l=>/^(request|done)=/.test(l)).map(l=>l.replace(/ ttft=[^ ]+ total=[^ ]+ tokens=/,' tokens='));
const round=v=>Number(v.toFixed(4));
for(const r of runs){
   assert.deepEqual(trace(r.tag),trace(old[0].tag));
   for(const key of ['gen','all','routed','gpuVectors','misses','attempted','accepted'])assert.equal(r[key],old[0][key]);
   if(r.coldJobs)assert.equal(r.coldJobs,r.misses);
   assert.deepEqual(r.diff,[]);
}
const result={};
function pool(name,rows){
   const sum=k=>rows.reduce((s,r)=>s+r[k],0),mean=k=>round(sum(k)/rows.length);
   const data=rows.flatMap(r=>read(r.tag+'.csv').split(/\r?\n/).map(l=>l.split(',').slice(1).map(Number)).filter(a=>a.length===4&&a.every(Number.isFinite)));
   result[name]={rates:rows.map(r=>r.decode),gen:sum('gen'),dt:round(sum('dt')),decode:round(sum('gen')/sum('dt')),full:round(sum('all')/sum('sec')),
      wall:mean('wall'),load:mean('loadMs'),moe:mean('moe'),gpuWait:mean('gpuWait'),peak:Math.max(...rows.map(r=>r.peak)),
      p95:rows.map(r=>r.p95),median:rows.map(r=>r.median),cpuCores:round(sum('cpu')/sum('wall')),
      boardMiB:data.length?Math.max(...data.map(r=>r[1])):null,util:data.length?round(data.reduce((s,r)=>s+r[0],0)/data.length):null};
   console.log(name,JSON.stringify(result[name]));
}
const on=runs.filter(r=>r.coldJobs);
assert.equal(on.length,2);
pool('control',runs.filter(r=>!r.coldJobs));pool('candidate',on);pool('allFused',[...old,...on]);
fs.writeFileSync(dir+'t12-summary.json',JSON.stringify(result,null,2)+'\n');
