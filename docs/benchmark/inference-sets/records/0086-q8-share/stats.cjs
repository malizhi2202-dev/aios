const fs=require('node:fs'),assert=require('node:assert/strict');
const dir=__dirname+'/',read=f=>fs.readFileSync(dir+f,'utf8').trimEnd().split(/\r?\n/);
const runs=JSON.parse(read('fresh.json').join('\n'));
const val=(l,k)=>Number(l.match(new RegExp('\\b'+k+'=([.\\d]+)'))[1]);
const sum=(a,f=x=>x)=>a.reduce((s,r)=>s+f(r),0),round=x=>+x.toFixed(4);
const loads=runs.report.map(m=>{
 const lines=read(m.tag+'.txt');
 const waves=lines.filter(x=>x.startsWith('wave='));
 const done=lines.filter(x=>x.startsWith('done='));
 const rows=waves.map((w,i)=>{
  const a=done.slice(i*2,i*2+2);
  assert.equal(a.length,2);
  assert.equal(val(w,'decoded'),sum(a,r=>val(r,'output')-1));
  const times=[...w.matchAll(/\(([\d.]+), (\d+), (\d+), (\d+)\)/g)];
  assert.ok(times.length>0);
  return {ids:a.map(r=>val(r,'done')),first:val(w,'first'),dt:val(w,'last')-val(w,'first'),n:val(w,'decoded'),gaps:times.slice(1).map(a=>+a[1])};
 });
 assert.equal(rows.length,16);
 const gaps=rows.flatMap(r=>r.gaps).sort((a,b)=>a-b);
 const p95=gaps[Math.ceil(.95*gaps.length)-1];
 return {...m,p95,rows};
});
function stats(group){
 const rows=group.flatMap(g=>g.rows),n=sum(rows,r=>r.n),sec=sum(rows,r=>r.dt);
 const decode=n/sec,full=(n+2*rows.length)/(sec+sum(rows,r=>r.first));
 const kv=sum(group,g=>g.kvMs*g.gen)/n;
 const avgFirst=sum(rows,r=>r.first)*1000/rows.length;
 return {decode,full,kv,avgFirst,peak:Math.max(...group.map(g=>g.peak))};
}
const [a1,b1,b2,a2]=loads;
const A=stats([a1,a2]),B=stats([b1,b2]);
const gain=(a,b)=>round(100*(b/a-1));
const pairs=a1.rows.map((r,i)=>{
 const a=r.dt+a2.rows[i].dt,b=b1.rows[i].dt+b2.rows[i].dt;
 return {ids:r.ids,baseSec:round(a),comboSec:round(b),gain:gain(b,a)};
});
console.log(JSON.stringify({A,B,decodePct:gain(A.decode,B.decode),fullPct:gain(A.full,B.full),kvPct:gain(A.kv,B.kv),
 forward:gain(a1.speed,b1.speed),reverse:gain(a2.speed,b2.speed),slower:pairs.filter(r=>r.gain<0).length,pairs,loads},null,2));
