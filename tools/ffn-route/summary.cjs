const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve('output',process.argv[2]||'ffn-route');
const partial=process.argv.includes('--partial');
const read=p=>fs.readFileSync(path.resolve(dir,p),'utf8').trim();
const set=fs.readFileSync(read('set.txt'),'utf8').trim().split(/\r?\n/).slice(1).map(r=>r.split('\t'));
const sum=a=>a.reduce((s,x)=>s+x,0),mean=a=>sum(a)/a.length;
const med=a=>{const s=[...a].sort((a,b)=>a-b);return (s[(s.length-1)>>1]+s[s.length>>1])/2};
const p95=a=>[...a].sort((a,b)=>a-b)[Math.ceil(a.length*.95)-1];
const pct=(x,y)=>100*(x/y-1);
const block=2368,dense=608*10*block*2,ends=[0,2,5,8,9];
const expected=['base','route','route','base','route','base','base','route','audit'];
const files=fs.readdirSync(dir).filter(f=>/^\d\d-.*\.txt$/.test(f)).sort();
if(!partial)assert.equal(files.length,expected.length);
let ref,work,routeTrace;
function traffic(a,mode){
 const stops=ends.map((_,k)=>sum(a.map(x=>x.end[k])));
 const groups=sum(stops),saved=sum(a.map(x=>x.saved)),eligible=a.filter(x=>x.n<=8).length;
 const fallback=sum(a.map(x=>x.fallback)),direct=sum(a.map(x=>x.direct)),predicted=groups+fallback;
 const checks=5*fallback+sum(stops.map((x,k)=>x*(k+1)));
 // Same logical convention as the weights. Count one use per distinct table
 // entry per forward even if multiple positions read the permutation.
 const metadata=mode==='base'?{priorBytes:0,normBytes:0,indexBytes:0}:
  {priorBytes:eligible*304*64,normBytes:checks*64,indexBytes:a.length*9728*8};
 return {steps:a.length,positions:sum(a.map(x=>x.n)),eligible,skipping:a.filter(x=>x.saved>0).length,
  direct,fallback,predicted,groups,stops,verified:sum(a.map(x=>x.verified)),saved,
  savedPerStep:saved/a.length,gateBytes:dense*a.length-saved,metadata,
  us:mean(a.map(x=>x.ns))/1000,medianUs:med(a.map(x=>x.ns))/1000,p95Us:p95(a.map(x=>x.ns))/1000};
}
const runs=files.map((file,i)=>{
 const mode=file.slice(3,-4);assert.equal(mode,expected[i]);
 const lines=read(file).split(/\r?\n/);
 assert(lines[0].includes('exit=0')&&lines.some(l=>l.includes('repacked_isa=avx512vnni'))&&lines.some(l=>l.includes('cpu_threads=12')));
 const proc=Object.fromEntries([...lines[0].matchAll(/(peak|privatePeak|wall|cpu)=([\d.]+)/g)].map(m=>[m[1],+m[2]]));
 const rows=lines.filter(x=>x.startsWith('ROW\t')).map(l=>{
  const [,,batch,id,n,hit,stop,t,end,steps,positions,,a,b]=l.split('\t'),ids=JSON.parse(a),ts=JSON.parse(b);
  assert.equal(ids.length,ts.length);assert(ids.length>0);
  assert(+n+Number(set[id][3])<=128&&ids.length<=+set[id][3]);
  assert.equal(stop,ids.length===+set[id][3]?'limit':'eos');
  return {id:+id,batch:+batch,n:+n,hit:+hit,stop,t:+t,end:+end,steps:+steps,positions:+positions,ids,first:ts[0]/1000,gaps:ts.slice(1).map((v,i)=>(v-ts[i])/1000)};
 });
 assert.equal(rows.length,33);
 const a=rows.slice(0,32);
 a.forEach((r,i)=>{assert.equal(r.id,i);assert.equal(+set[i][0]+1,r.batch)});
 assert.equal(rows[32].batch,11);assert.equal(rows[32].id,1);
 assert.deepEqual(rows[32].ids,rows[1].ids);assert.equal(rows[32].stop,rows[1].stop);
 const signature=rows.map(({batch,id,n,hit,stop,steps,positions,ids})=>({batch,id,n,hit,stop,steps,positions,ids}));
 ref??=signature;assert.deepEqual(signature,ref);
 const other=lines.filter(l=>l.startsWith('OTHER ')).map(l=>l.split(' ').slice(1).map(Number));
 assert.equal(other.length,12);other.forEach(([b],i)=>assert.equal(b,i));
 const trace=lines.filter(l=>l.startsWith('ROUTE ')).map(l=>{
  const [batch,n,ns,direct,fallback,...tail]=l.split(' ').slice(1).map(Number);
  const end=tail.slice(0,5),[saved,verified]=tail.slice(5);
  assert.equal(tail.length,7);assert(n>=1&&n<=64&&ns>0);
  assert.equal(direct+fallback+sum(end),304);
  assert.equal(saved,sum(end.map((v,i)=>v*block*(10-ends[i]))));
  if(mode==='base'||n>8)assert.equal(direct,304);
  assert.equal(verified,mode==='audit'?n:0);
  return {batch,n,ns,direct,fallback,end,saved,verified}
 });
 const shape={other,sizes:trace.map(x=>[x.batch,x.n])};
 work??=shape;assert.deepEqual(shape,work);
 if(mode!=='base'){
  const r=trace.map(({direct,fallback,end,saved})=>[direct,fallback,end,saved]);
  routeTrace??=r;assert.deepEqual(r,routeTrace);
 }
 const measured=trace.filter(r=>r.batch>=1&&r.batch<=10);
 const groups=Array.from({length:10},(_,idx)=>{
  const b=idx+1,items=a.filter(r=>r.batch===b),part=measured.filter(r=>r.batch===b);
  const {t,steps,positions}=items[0];assert.equal(steps,part.length);assert.equal(positions,sum(part.map(x=>x.n)));
  assert(items.every(r=>r.steps===steps&&r.positions===positions&&r.t===t));
  const out=sum(items.map(r=>r.ids.length)),s=traffic(part,mode);
  return {b,width:items.length,t,out,totalBytes:other[b][1]+s.gateBytes,...s}
 });
 const tokens=sum(groups.map(g=>g.out)),us=sum(groups.map(g=>g.t)),allBytes=sum(groups.map(g=>g.totalBytes));
 const metrics={tokens,tps:tokens*1e6/us,seconds:us/1e6,allBytes,first:med(a.map(x=>x.first)),p95First:p95(a.map(x=>x.first)),gap95:p95(a.flatMap(x=>x.gaps)),...proc};
 for(const width of [1,2,4,8]){
  const part=groups.filter(g=>g.width===width);
  metrics['tps'+width]=sum(part.map(g=>g.out))*1e6/sum(part.map(g=>g.t));
 }
 for(const [k,sub] of [...['short','long','brief','medium'].map(s=>[s,a.filter(r=>set[r.id][4]===s)]),
  ['miss',a.filter(x=>x.hit===0)],['hit',a.filter(x=>x.hit>0)],['repeat',[rows[32]]]]){
  metrics[k+'Count']=sub.length;
  if(sub.length){metrics[k+'First']=med(sub.map(x=>x.first));metrics[k+'End']=med(sub.map(x=>x.end))/1000}
 }
 const exec=traffic(measured,mode);
 const sizes={};
 for(const [label,lo,hi] of [['one',1,1],['two',2,2],['three',3,3],['four',4,4],['fiveToEight',5,8],['wide',9,64]]){
  const part=measured.filter(x=>x.n>=lo&&x.n<=hi);if(part.length)sizes[label]=traffic(part,mode);
 }
 console.log(file,metrics.tps.toFixed(4),tokens,exec.steps,exec.positions,exec.us.toFixed(3),exec.saved,exec.verified);
 return {file,mode,metrics,exec,groups,sizes}
});
if(partial)process.exit(0);
const M={};
for(const mode of ['base','route']){
 const list=runs.filter(x=>x.mode===mode);assert.equal(list.length,4);
 const value=f=>med(list.map(f));
 M[mode]={...Object.fromEntries(Object.keys(list[0].metrics).map(k=>[k,value(x=>x.metrics[k])])),
  layerUs:value(x=>x.exec.us),medianUs:value(x=>x.exec.medianUs),p95Us:value(x=>x.exec.p95Us)};
}
const pairs=[[0,1],[3,2],[5,4],[6,7]].map(([b,r])=>({b,r,tpsPercent:pct(runs[r].metrics.tps,runs[b].metrics.tps),layerPercent:pct(runs[r].exec.us,runs[b].exec.us)}));
const {base:B,route:R}=M,E=runs[1].exec;
assert.equal(B.allBytes-R.allBytes,E.saved);
assert.equal(runs[8].exec.verified,E.positions);
const gains={tpsPercent:pct(R.tps,B.tps),layerPercent:pct(R.layerUs,B.layerUs),savedGUPct:100*E.saved/(dense*E.steps),
 savedUpPct:200*E.saved/(dense*E.steps),savedModelPct:100*E.saved/B.allBytes,finishRate:100*E.groups/E.predicted,
 allActive:100*E.skipping/E.steps,logicalMetaPerStep:sum(Object.values(E.metadata))/E.steps};
const input={lo:Math.min(...ref.slice(0,32).map(r=>r.n)),hi:Math.max(...ref.slice(0,32).map(r=>r.n)),limit:ref.slice(0,32).filter(r=>r.stop==='limit').length};
let controlMatches=0;
if(fs.existsSync(dir+'/control.txt')){
 const control=read('control.txt').split(/\r?\n/).filter(l=>l.startsWith('ROW\t')).map(l=>{
  const [,,batch,id,n,hit,stop,,,steps,positions,,ids]=l.split('\t');
  return {batch:+batch,id:+id,n:+n,hit:+hit,stop,steps:+steps,positions:+positions,ids:JSON.parse(ids)};
 });
 assert.deepEqual(control,ref);
 controlMatches=control.length;
}
const summary={input,M,gains,pairs,runs,controlMatches};
console.log(JSON.stringify({input,M,gains,pairs,exec:E},null,2));
fs.writeFileSync(dir+'/results.json',JSON.stringify(summary,null,2)+'\n');
