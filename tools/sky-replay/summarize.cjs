const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve('output',process.argv[2]||'sky-replay');
const previous='output/host-opt-20261216-a/serial-20261216-101139/';
const modes=['original','base','adaptive','adaptive','base','original'];
const read=f=>fs.readFileSync(f,'utf8').trim();
function med(xs){const a=[...xs].sort((a,b)=>a-b);return (a[(a.length-1)>>1]+a[a.length>>1])/2}
function summarize(rows){
 const v=Object.fromEntries(['tps','dps','firstMs','p95GapMs','elapsedMs','forwards','accepted','projectRows'].map(k=>[k,med(rows.map(r=>r[k]))]));
 for(const k of ['positions','opps','hints','offered','verified','lookupMs'])if(rows[0][k]!=null)v[k]=med(rows.map(r=>r[k]));
 return v;
}
const baseline={};
function parse(file,mode){
 const raw=read(file),lines=raw.split(/\r?\n/);
 for(const s of ['exit=0','prefetch=3 blocks=0 wait_ms=0','cpu_threads=12 small_batch_cap=8 caller_pinned=true','repacked_isa=avx512vnni cpu_forecast=3','repacked_bytes: 2545867520','gpu_rows: 0'])assert(raw.includes(s),s);
 const traced=mode==='base'||mode==='adaptive';
 const trace=new Map();
 for(const l of lines.filter(l=>l.startsWith('TRACE\t'))){
  const [,r,q,pos,opps,reads,hints,offered,verified,ns,copy,depth]=l.split('\t');
  trace.set(r+'-'+q,{positions:+pos,opps:+opps,reads:+reads,hints:+hints,offered:+offered,verified:+verified,lookupMs:+ns/1e6,copyMs:+copy/1e6,depths:JSON.parse(depth)});
 }
 assert.equal(trace.size,traced?8:0);
 const rows=lines.filter(l=>l.startsWith('ROW\tcpu\t1\t')).map((l,i)=>{
  const [,,,r,q,us,n,cpu,gpu,fw,accepted,t,s,question,answer]=l.split('\t');
  const ids=JSON.parse(t),ts=JSON.parse(s),key=r+'-'+q;
  assert.equal(key,Math.floor(i/2)+'-'+(i%2));
  assert.equal(+n,+q?27:16);assert(+cpu>0&&+gpu===0);
  assert.equal(ids.length,ts.length);assert.equal(ids.length,+r?(+q?25:64):8);
  if(!+q)assert.equal(question,'为什么白天的天空是蓝色的？');
  const ref={question,answer,ids,inputs:+n,stop:ids.length===(+r?64:8)?'limit':'eos'};
  if(mode==='history')baseline[key]=ref;else assert.deepEqual(ref,baseline[key],file+' row '+key);
  const gaps=ts.slice(1).map((x,j)=>x-ts[j]).sort((a,b)=>a-b);
  assert(gaps[0]>=0&&ts[0]>0&&ts.at(-1)<=+us);
  const tr=trace.get(key);
  if(tr){
   assert.equal(tr.depths.reduce((x,y)=>x+y,0),tr.hints);
   assert.equal(tr.depths.reduce((x,y,j)=>x+y*j,0),tr.offered);
   assert(tr.verified<=tr.offered&&tr.verified<=+accepted);
   if(mode==='base')assert.equal(tr.opps,0);
  }
  return {round:+r,prompt:+q?'abstract':'sky',tokens:ids.length,forwards:+fw,accepted:+accepted,projectRows:+cpu,
   elapsedMs:+us/1000,tps:ids.length*1e6/us,dps:(ids.length-1)*1e6/(ts.at(-1)-ts[0]),firstMs:ts[0]/1000,p95GapMs:gaps[Math.ceil(.95*gaps.length)-1]/1000,...tr};
 });
 assert.equal(rows.length,8);
 const result={mode,file:path.basename(file),rows};
 for(const name of ['sky','abstract'])result[name]=summarize(rows.filter(r=>r.round&&r.prompt===name));
 console.log(result.file,...['sky','abstract'].map(k=>[result[k].tps.toFixed(3),result[k].dps.toFixed(3),result[k].forwards,result[k].accepted,result[k].verified??'-'].join(' ')));
 return result;
}
const history=parse(previous+'cpu.log','history');
const summary=JSON.parse(read(previous+'summary.json')).filter(v=>v.mode==='cpu'&&v.n===1);
for(const [i,name] of ['sky','abstract'].entries()){
 const ref=summary.find(v=>v.idx===i);
 for(const k of ['tps','dps','forwards','accepted'])assert.equal(+history[name][k].toFixed(3),ref[k]);
}
const runs=[];
for(const [i,mode] of modes.entries()){
 const file=dir+'/0'+i+'-'+mode+'.log';
 if(process.argv.includes('--partial')&&!fs.existsSync(file))break;
 const r=parse(file,mode);
 for(const [j,x] of r.rows.entries()){
  const old=history.rows[j];
  if(mode!=='adaptive')for(const k of ['projectRows','forwards','accepted'])assert.equal(x[k],old[k]);
 }
 runs.push(r);
}
if(process.argv.includes('--partial'))process.exit();
const results={};
for(const k of ['sky','abstract']){
 const out=results[k]={};
 for(const m of new Set(modes)){
  const samples=runs.filter(r=>r.mode===m).flatMap(r=>r.rows).filter(x=>x.round&&x.prompt===k);
  assert.equal(samples.length,6);
  const v=out[m]=summarize(samples);
  for(const field of ['forwards','accepted','projectRows','positions','hints','verified'])assert.equal(new Set(samples.map(x=>x[field])).size,1);
  v.historyPct=100*(v.tps/history[k].tps-1);
  v.overOriginalPct=100*(v.tps/out.original.tps-1);
  v.roundTps=samples.map(x=>x.tps);
 }
 out.adaptive.overBasePct=100*(out.adaptive.tps/out.base.tps-1);
 out.adaptive.pairedPct=[[2,1],[3,4]].map(([a,b])=>100*(runs[a][k].tps/runs[b][k].tps-1));
}
fs.writeFileSync(dir+'/result.json',JSON.stringify({history,runs,results},null,2)+'\n');
