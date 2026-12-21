// Usage: node paired.cjs <set.tsv> <base.txt> <candidate.txt> [...same order...]
// Run check.cjs first. All times are engine times, exclusive of process/model load.
const fs=require('node:fs'),assert=require('node:assert/strict');
const [set,...files]=process.argv.slice(2);
assert.ok(files.length && files.length%2===0);
const read=p=>fs.readFileSync(p,'utf8').trimEnd().split(/\r?\n/);
const meta=read(set).slice(1).map(l=>l.split('\t'));
const num=(s,k)=>Number(s.match(new RegExp('\\b'+k+'=([.\\d]+)'))[1]);
function parse(p){
 const lines=read(p);
 assert.equal(JSON.parse(lines.at(-1)).code,0);
 const waves=lines.filter(l=>l.startsWith('wave='));
 const done=lines.filter(l=>l.startsWith('done='));
 const req=lines.filter(l=>l.startsWith('request='));
 assert.equal(waves.length,meta.length);
 assert.equal(done.length,meta.length);
 return waves.map((w,i)=>{
   const [,id,,limit,style,scene]=meta[i];
   assert.equal(num(w,'lanes'),1);
   assert.equal(num(req[i],'limit'),+limit);
   assert.equal(num(req[i],'request'),+id);
   assert.equal(num(done[i],'done'),+id);
   const tokens=done[i].split(' tokens=')[1];
   const n=JSON.parse(tokens).length,first=num(w,'first'),sec=num(w,'last');
   assert.equal(num(w,'decoded'),n-1);
   return {id,style,scene,n,first,sec,dt:sec-first,trace:[req[i],tokens,done[i].match(/stop=(\w+)/)[1]]};
 });
}
const runs=files.map(parse);
for(const r of runs.slice(1))assert.deepEqual(r.map(a=>a.trace),runs[0].map(a=>a.trace));
const round=x=>+x.toFixed(4);
function metrics(rows){
 const sum=k=>rows.reduce((s,r)=>s+r[k],0);
 return {requests:rows.length,decode:round((sum('n')-rows.length)/sum('dt')),
   full:round(sum('n')/sum('sec')),meanTTFT:round(sum('first')/rows.length)};
}
function paired(keep){
 const a=runs.filter((_,i)=>i%2===0).flat().filter(keep),b=runs.filter((_,i)=>i%2===1).flat().filter(keep);
 return {control:metrics(a),candidate:metrics(b),faster:b.filter((r,i)=>r.dt<a[i].dt).length};
}
const groups={all:paired(()=>true),first:paired(r=>r.id===meta[0][1]),later:paired(r=>r.id!==meta[0][1])};
for(const key of ['style','scene','id']){
 groups[key]=Object.fromEntries([...new Set(runs[0].map(r=>r[key]))].map(v=>[v,paired(r=>r[key]===v)]));
}
console.log(JSON.stringify(groups,null,2));
