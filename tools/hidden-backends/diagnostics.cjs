// Compare elapsed time on matched whole batches; parallel lanes are dependent.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve('output',process.argv[2]||'hidden-backends-v1');
const backend=process.argv[3],dir=root+'/'+backend;
const {M,runs,mismatch}=JSON.parse(fs.readFileSync(dir+'/results.json','utf8'));
assert.equal(mismatch.length,0);
const data={};
const sum=a=>a.reduce((s,x)=>s+x,0);
for(const kind of ['solo','mixed']){
 const g=runs.map(r=>r[kind].groups);
 const rows=g[0].map((q,i)=>{
  const b=(g[0][i].elapsed+g[3][i].elapsed)/2;
  const a=(g[1][i].elapsed+g[2][i].elapsed)/2;
  const r=g[1][i];
  return {batch:q.batch,width:q.width,baseUs:b,adaptiveUs:a,savedUs:b-a,tokens:q.tokens,
      stepsSaved:q.steps-r.steps,positionsSaved:q.positions-r.positions,offers:r.hints,verified:r.verified,
      firstGain:100*(g[0][i].elapsed/g[1][i].elapsed-1),secondGain:100*(g[3][i].elapsed/g[2][i].elapsed-1)};
 });
 const all=(k)=>sum(rows.map(r=>r[k]));
 const total=all('baseUs'),test=all('adaptiveUs');
 const count=rows.length,dist=[];
 let seed=151593;
 for(let j=0;j<10000;j++){
  let base=0,trial=0;
  for(let i=0;i<count;i++){
   seed=(Math.imul(seed,1664525)+1013904223)>>>0;
   const p=rows[Math.floor(seed/4294967296*count)];
   base+=p.baseUs;trial+=p.adaptiveUs;
  }
  dist.push(100*(base/trial-1));
 }
 dist.sort((a,b)=>a-b);
 const v=M[kind].adaptive,b=M[kind].base;
 const x=data[kind]={
   gain:100*(total/test-1),interval:[dist[250],dist[9749]],
   stepsSaved:all('stepsSaved'),positionsSaved:all('positionsSaved'),
   fewer:rows.filter(q=>q.stepsSaved>0).length,more:rows.filter(q=>q.stepsSaved<0).length,
   faster:rows.filter(q=>q.savedUs>0).length,
   bothFaster:rows.filter(q=>q.firstGain>0&&q.secondGain>0).length,
   bothSlower:rows.filter(q=>q.firstGain<0&&q.secondGain<0).length,
   totalMsSaved:(total-test)/1000,
   directlyVerified:all('verified'),
   totalAcceptedChange:v.accepted-b.accepted,
   maxObservedDepth:Math.max(...Array.from({length:15},(_,i)=>v['d'+(i+1)]?i+1:0)),
   rows
 };
 assert.equal(x.stepsSaved,b.steps-v.steps);
 assert.equal(x.positionsSaved,b.positions-v.positions);
 // With no concurrent lanes each additional accepted token saves one pass.
 // Mixed batches can shorten a non-critical lane without saving a pass.
 if(kind==='solo')assert.equal(x.totalAcceptedChange,x.stepsSaved);
 console.log(backend,kind,'main gain and paired range %',...[v.gain,...x.interval].map(n=>n.toFixed(2)),'forward reduction',x.stepsSaved,'directly verified',x.directlyVerified,'max depth',x.maxObservedDepth);
}
fs.writeFileSync(dir+'/diagnostics.json',JSON.stringify(data,null,2)+'\n');
