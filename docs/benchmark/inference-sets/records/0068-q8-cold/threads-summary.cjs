const fs=require('node:fs'),assert=require('node:assert/strict'),dir=__dirname+'/';
const read=f=>fs.readFileSync(dir+f,'utf8').trim();
const runs=JSON.parse(read('threads.json'));
assert.equal(runs.length,8);
const round=x=>+x.toFixed(4),pool={};
for(const n of [8,10,12,16]){
 const pair=runs.filter(r=>JSON.parse(read(r.tag+'.txt').split('\n')[0]).opts.AIOS_Q4_THREADS===String(n));
 assert.equal(pair.length,2);
 for(const r of pair){
    for(const key of ['gen','all','routed','gpuVectors','misses','attempted','accepted','coldJobs','coldRows'])assert.equal(r[key],runs[0][key]);
    assert.deepEqual(r.diff,[]);
 }
 const sum=k=>pair[0][k]+pair[1][k],mean=k=>round(sum(k)/2);
 const samples=pair.flatMap(r=>read(r.tag+'.csv').split(/\r?\n/).map(l=>l.split(',').slice(1).map(Number)).filter(a=>a.length===4&&a.every(Number.isFinite)));
 pool[n]={rates:pair.map(r=>r.decode),decode:round(sum('gen')/sum('dt')),full:round(sum('all')/sum('sec')),
    wall:mean('wall'),loadMs:mean('loadMs'),cpuCores:round(sum('cpu')/sum('wall')),peak:Math.max(...pair.map(r=>r.peak)),
    boardPeakMiB:samples.length?Math.max(...samples.map(a=>a[1])):null,
    boardUtil:samples.length?round(samples.reduce((s,a)=>s+a[0],0)/samples.length):null,
    coldJoin:mean('coldJoin'),gpuWait:mean('gpuWait'),p95:pair.map(r=>r.p95)};
 console.log(n,JSON.stringify(pool[n]));
}
fs.writeFileSync(dir+'threads-summary.json',JSON.stringify(pool,null,2)+'\n');
