const {read,compare}=require('./analyze.cjs');
const assert=require('node:assert/strict');
const qas=require('../0037-cpu-waves/set.cjs');
const fixed=()=> {
 const old=require('../0039-cpu-joint/quality.json');
 const next=read('qa-both',8,'../../0037-wave37.tsv');
 const failed=[],passed=[];
 for(const {id,prompt,text} of next.rows){
   const [,q,expected]=qas[id];assert.equal(q,prompt);
   if(!expected)continue;
   const value=text.replace(/<\|(?:im_end|endoftext)\|>$/,'').trim();
   if(value===expected)passed.push(id);else failed.push({id,value,expected});
 }
 assert.equal(passed.length+failed.length,24);
 return {failed,passed,vs0039:compare(old.joint,next),vsQ8:compare(old.q8,next),next};
};
const full=()=>{
 const [a,b]=['full-base','full-both'].map(n=>read(n,8,'../0037-cpu-waves/full.tsv'));
 return {a,b,diff:compare(a,b),ratio:b.perf.tps/a.perf.tps};
};
function summary(w){
 const modes=['base','both',...([1,8].includes(w)?['cache','depth']:[]),'repeat-base','repeat-both'];
 const cases=modes.map(k=>read(k,w));
 const results=cases.map(c=>({diff:compare(cases[0],c),...c.perf}));
 const sum=(arr,f)=>arr.reduce((n,row)=>n+f(row),0);
 const merged=mode=>{
   const rows=results.filter(r=>r.name===mode||r.name==='repeat-'+mode);
   const seconds=sum(rows,r=>r.sec),tokens=sum(rows,r=>r.decoded);
   const all=cases.filter(c=>rows.some(r=>r.name===c.perf.name)).flatMap(c=>c.waves);
   const delays=all.flatMap(b=>b.times.slice(1).map(x=>x[0])).sort((a,b)=>a-b);
   const byDepth=[0,1,2,3].map(k=>[0,1].map(i=>sum(rows,r=>r.byDepth[k][i])));
   return {runs:rows.length,tps:tokens/seconds,tokens,seconds,peak:Math.max(...rows.map(r=>r.peak)),
     e2e:(tokens+8*rows.length)/sum(all,w=>w.last),gap95:delays[Math.ceil(.95*delays.length)-1],
     avgLane:sum(rows,r=>r.avgLane)/rows.length,byDepth,
     ...Object.fromEntries('attempted accepted queued ready diff_waits diff_wait_ns retained diff_bytes draft_ms misses'.split(' ').map(k=>[k,sum(rows,r=>r[k])]))};
 };
 const base=merged('base'),both=merged('both');
 return {w,base,both,ratio:both.tps/base.tps,results};
}
const task=process.argv[2];
const report=task==='qa'?fixed():task==='full'?full():[1,2,4,8].map(summary);
console.log(JSON.stringify(report,null,2));
