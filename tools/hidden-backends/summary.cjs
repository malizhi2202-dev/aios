const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const root=path.resolve('output',process.argv[2]||'hidden-backends-v1');
const retry=process.argv[3]==='packed3',backend=retry?'packed':process.argv[3];
assert(['cpu','packed','tensor'].includes(backend));
const dir=path.resolve(root,process.argv[3]);
const read=f=>fs.readFileSync(path.resolve(dir,f),'utf8').trim().replace(/^\uFEFF/,'');
const set=fs.readFileSync(read('../set.txt'),'utf8').trim().split(/\r?\n/).slice(1).map(x=>x.split('\t'));
assert.equal(set.length,32);
const sum=a=>a.reduce((x,y)=>x+y,0),avg=a=>sum(a)/a.length;
const med=a=>{let v=[...a].sort((a,b)=>a-b);return (v[(v.length-1)>>1]+v[v.length>>1])/2};
const p95=a=>[...a].sort((a,b)=>a-b)[Math.ceil(a.length*.95)-1];
const pct=(x,y)=>100*(x/y-1);
const order=['base','adaptive','adaptive','base'];
const files=fs.readdirSync(dir).filter(f=>/^\d\d-.*\.txt$/.test(f)).sort();
const partial=process.argv.includes('--partial');
if(!partial)assert.equal(files.length,order.length);
const ref={},shape={},runs=[],mismatch=[];
const fields=['proposed','accepted','opps','reads','hints','changed','offered','twos','oldHit','newHit','helped','hurt','pairHit','copyNs','headNs','fullBytes','tiledBytes','extra','verified','cpuRows','gpuRows','mappedBytes','fileBytes',...Array.from({length:15},(_,i)=>'d'+(i+1))];
for(const [index,file] of files.entries()){
 const name=file.slice(3,-4);assert.equal(name,retry&&order[index]==='adaptive'?'cap3':order[index]);
 const mode=order[index];
 const lines=read(file).split(/\r?\n/);
 assert(lines[0].includes('exit=0')&&lines.some(l=>l.includes('mode='+backend+' kv_bytes='+(backend==='cpu'?'0':'302874624'))));
 if(backend==='cpu')assert(lines.some(l=>l.includes('cpu_forecast=3')));
 else assert(lines.some(l=>/cuda_graphs=[1-9]/.test(l)));
 const resources=Object.fromEntries([...lines[0].matchAll(/(peak|privatePeak|wall|cpu)=([\d.]+)/g)].map(m=>[m[1],+m[2]]));
 const gpu=read(file.replace('.txt','.csv')).split(/\r?\n/).slice(1).map(l=>l.split(',').map(s=>s.trim()));
 assert(gpu.length>1);
 resources.gpuMiB=Math.max(...gpu.map(r=>+r[3]));
 const busy=gpu.filter(r=>+r[3]>2000&&+r[5]>40);
 if(busy.length){resources.smMHz=med(busy.map(r=>+r[7]));resources.maxTemp=Math.max(...busy.map(r=>+r[6]))}
 let allCounters=Array(fields.length).fill(0);
 const result={file,mode,resources};
 for(const [round,label] of ['mixed','solo'].entries()){
  const traces=lines.filter(l=>l.startsWith('TRACE '+round+' ')).map((l,i)=>{
   assert.equal(+l.split(' ')[2],i);
   const v=JSON.parse(l.slice(l.indexOf('[')));assert.equal(v.length,fields.length);
   allCounters=allCounters.map((x,j)=>x+v[j]);
   return Object.fromEntries(fields.map((k,j)=>[k,v[j]]));
  });
  const num=round?32:10;
  assert.equal(traces.length,num+2);
  const rows=lines.filter(l=>l.startsWith('ROW\t'+round+'\t')).map(l=>{
   const [,,batch,id,n,hit,stop,elapsed,finish,steps,positions,saved,a,b]=l.split('\t');
   const ids=JSON.parse(a),times=JSON.parse(b);
   assert.equal(ids.length,times.length);assert(ids.length>0);
   assert(+n+(+set[id][3])<=128);assert(ids.length<=+set[id][3]);
   assert.equal(stop,ids.length===+set[id][3]?'limit':'eos');
   return {id:+id,batch:+batch,n:+n,hit:+hit,stop,elapsed:+elapsed,finish:+finish/1000,steps:+steps,positions:+positions,saved:+saved,ids,first:times[0]/1000,gaps:times.slice(1).map((v,i)=>(v-times[i])/1000)};
  });
  assert.equal(rows.length,33);assert.equal(rows[32].batch,num+1);assert.equal(rows[32].id,1);
  assert.deepEqual(rows[1].ids,rows[32].ids);
  const a=rows.slice(0,32);
  a.forEach((r,i)=>{assert.equal(r.id,i);assert.equal(r.batch,(round?i:+set[i][0])+1)});
  const signature=rows.map(r=>[r.id,r.batch,r.n,r.hit,r.stop,r.ids]);
  ref[label]??=signature;
  for(let i=0;i<33;i++)if(JSON.stringify(signature[i])!==JSON.stringify(ref[label][i]))mismatch.push([file,label,i]);
  const groups=Array.from({length:num},(_,j)=>{
   const b=j+1,items=a.filter(r=>r.batch===b),v=traces[b];
   const {steps,positions,elapsed,saved}=items[0];
   assert(items.every(x=>x.steps===steps&&x.positions===positions&&x.elapsed===elapsed));
   const tokens=sum(items.map(x=>x.ids.length));
   assert(v.accepted<=v.proposed&&v.fullBytes<=v.tiledBytes);
   assert(v.hints<=v.opps&&v.reads<=v.opps&&v.twos<=v.hints&&v.offered>=v.hints+v.twos);
   assert(v.newHit<=v.hints&&v.oldHit<=v.hints&&v.pairHit<=v.twos&&v.pairHit<=v.newHit);
   assert.equal(v.newHit-v.oldHit,v.helped-v.hurt);
   assert(v.helped+v.hurt<=v.changed&&v.changed<=v.hints&&v.copyNs<=v.headNs);
   if(mode==='base')assert.equal(v.opps+v.headNs,0);
   if(mode==='base')assert.equal(v.copyNs+v.reads+v.extra+v.verified,0);
   assert.equal(v.hints,sum(Array.from({length:15},(_,j)=>v['d'+(j+1)])));
   assert.equal(v.offered,sum(Array.from({length:15},(_,j)=>(j+1)*v['d'+(j+1)])));
   assert(v.verified<=v.offered&&v.verified<=v.accepted&&v.hints-v.twos===v.d1);
   assert(v.extra<=v.offered);
   if(backend!=='tensor')assert(v.offered<=7*v.hints);
   if(retry)assert(!Array.from({length:12},(_,i)=>v['d'+(i+4)]).some(Boolean));
   if(backend==='packed')assert.equal(v.extra,v.offered);
   if(backend==='cpu')assert(v.cpuRows>0&&!v.gpuRows);
   else assert(v.gpuRows>0&&!v.cpuRows);
   return {batch:b,width:items.length,steps,positions,elapsed,saved,tokens,...v};
  });
  const count=k=>sum(groups.map(g=>g[k]));
  const fixed=groups.map(({elapsed,headNs,copyNs,...rest})=>rest);
  const key=mode+label;shape[key]??=fixed;assert.deepEqual(shape[key],fixed);
  const m=Object.fromEntries(['steps','tokens','positions',...fields].map(k=>[k,count(k)]));
  m.us=count('elapsed');m.tps=m.tokens*1e6/m.us;m.perFull=m.tokens/m.steps;m.first=med(a.map(x=>x.first));
  m.p95First=p95(a.map(x=>x.first));m.p95Gap=p95(a.flatMap(x=>x.gaps));
  m.headMs=m.headNs/1e6;m.copyMs=m.copyNs/1e6;m.otherMs=m.us/1000-m.headMs;
  if(backend==='tensor'){
   m.bytesToken=m.fullBytes/m.tokens/2**20;m.tiledToken=m.tiledBytes/m.tokens/2**20;
  }
  m.copyMiB=m.reads*10240/2**20;
  m.limit=a.filter(r=>r.stop==='limit').length;
  m.minInput=Math.min(...a.map(r=>r.n));m.maxInput=Math.max(...a.map(r=>r.n));
  for(const w of [1,2,4,8]){
   const g=groups.filter(q=>q.width===w);if(g.length)m['tps'+w]=sum(g.map(q=>q.tokens))*1e6/sum(g.map(q=>q.elapsed));
  }
  for(const [k,v] of [...['short','long','medium','brief'].map(k=>[k,a.filter(r=>set[r.id][4]===k)]),
   ['hit',a.filter(r=>r.hit>0)],['miss',a.filter(r=>!r.hit)],['repeat',[rows[32]]]]){
   m[k+'Count']=v.length;
   if(v.length){m[k+'First']=med(v.map(r=>r.first));m[k+'End']=med(v.map(r=>r.finish))}
  }
  result[label]={metrics:m,groups};
 }
 const totals=lines.find(l=>l.startsWith('stats='));
 for(const [name,j] of [['projection_bytes',15],['tiled_projection_bytes',16]])assert.equal(+totals.match(new RegExp(name+': (\\d+)'))[1],allCounters[j]);
 console.log(file,...['mixed','solo'].map(k=>{const v=result[k].metrics;return [v.tps.toFixed(2),v.tokens,v.steps,v.positions,v.hints,v.verified,v.headMs.toFixed(1)]}));
 runs.push(result);
}
console.log('mismatch records',mismatch.length,mismatch.slice(0,5));
if(partial)process.exit(0);
const M={mixed:{},solo:{}};
for(const kind of Object.keys(M)){
 for(const mode of new Set(order)){
  const part=runs.filter(r=>r.mode===mode).map(r=>r[kind].metrics);assert.equal(part.length,2);
  const v=Object.fromEntries(Object.keys(part[0]).map(k=>[k,avg(part.map(x=>x[k]))]));
  M[kind][mode]=v;
  const b=M[kind].base;
  v.gain=pct(v.tps,b.tps);v.stepChange=pct(v.steps,b.steps);if(backend==='tensor')v.byteChange=pct(v.bytesToken,b.bytesToken);
  v.headBudgetMs=b.us/1000-v.otherMs;
  v.equalSpeedPerOppUs=v.opps?v.headBudgetMs*1000/v.opps:null;
  v.costPerOppUs=v.opps?v.headMs*1000/v.opps:null;
  v.zeroCostGain=pct(b.us/1000,v.otherMs);
  v.meanOtherPerFullMs=v.otherMs/v.steps;
  v.netFirst=v.helped-v.hurt;
  v.positionChange=pct(v.positions,b.positions);
  v.usPerStep=v.us/v.steps;
  v.usPerStepChange=pct(v.usPerStep,b.usPerStep);
  const [a,c]=runs.filter(r=>r.mode===mode).map(r=>r[kind].metrics.tps);
  const bases=runs.filter(r=>r.mode==='base').map(r=>r[kind].metrics.tps);
  v.forwardGain=pct(a,bases[0]);v.reverseGain=pct(c,bases[1]);
  const u=runs.find(r=>r.mode===mode)[kind].groups,orig=runs[0][kind].groups;
  v.fewer=u.filter((g,i)=>g.steps<orig[i].steps).length;
  v.more=u.filter((g,i)=>g.steps>orig[i].steps).length;
 }
}
const crossSchedule=ref.solo.map((r,i)=>JSON.stringify(r[5])===JSON.stringify(ref.mixed[i][5])?null:i).filter(x=>x!==null);
console.log(backend,'cross-schedule differences',crossSchedule);
fs.writeFileSync(dir+'/results.json',JSON.stringify({backend,retry,M,mismatch,crossSchedule,runs},null,2)+'\n');
assert.equal(mismatch.length,0);
assert(M.solo.adaptive.hints>0);
