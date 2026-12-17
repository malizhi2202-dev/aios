const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const root=process.argv[2]||'docs/benchmark/inference-sets/records/0016-cpu-consensus';
const partial=process.argv.includes('--partial');
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const file=f=>path.join(root,f);
const hash=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const setPath=read(file('set.txt'))[0],questions=read(setPath).slice(1).map(l=>l.split('\t'));
const folder=path.dirname(setPath),prev=new Set();
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]/gu,'');
for(const f of fs.readdirSync(folder).filter(f=>f.endsWith('.tsv')&&f<path.basename(setPath))){
 for(const row of read(path.join(folder,f)).slice(1))prev.add(clean(row.split('\t')[6]));
}
assert.equal(questions.length,32);
for(const [i,r] of questions.entries()){
 assert.equal(+r[1],i);assert(!prev.has(clean(r[6])));prev.add(clean(r[6]));assert(Buffer.byteLength(r[6])<=128);
}
const sum=(a,fn=x=>x)=>a.reduce((s,r,i)=>s+fn(r,i),0);
const avg=a=>sum(a)/a.length;
const sorted=a=>[...a].sort((a,b)=>a-b);
const median=a=>{const x=sorted(a);return (x[(x.length-1)>>1]+x[x.length>>1])/2};
const p95=a=>sorted(a)[Math.ceil(.95*a.length)-1];
const pct=(a,b)=>100*(a/b-1);
const f=x=>+x.toFixed(3);
function parse(name){
 const ls=read(file(name+'.log'));
 assert(ls[0].includes('exit=0')&&ls[0].endsWith('set='+hash(setPath).toUpperCase()));
 for(const s of ['cpu_threads=12 small_batch_cap=8 caller_pinned=true','repacked_isa=avx512vnni cpu_forecast=3','gpu_rows: 0','repacked_bytes: 2545867520'])assert(ls.some(x=>x.includes(s)),s);
 const ac=read(file(name+'.csv')).slice(1).map(l=>l.split(',')[1]);
 const groups=new Map();
 let group;
 for(const l of ls){
   if(l.startsWith('ARM ')){
     const [,a,r,b]=l.split(' ').map(Number);
     const key=r+'-'+b;
     if(!groups.has(key))groups.set(key,{r,b,first:a,arms:[]});
     const g=groups.get(key);
     assert(!g.arms[a]);
     g.arms[a]=group={r,b,a,rows:[]};
   }else if(l.startsWith('TRACE ')){
     const [,r,b]=l.split(' ');
     assert.equal(+r,group.r);assert.equal(+b,group.b);
     group.trace=JSON.parse(l.slice(l.indexOf('[')));
   }else if(l.startsWith('VOTE ')){
     const [,r,b,tries,wins,losses]=l.split(' ').map(Number);
     assert.equal(r,group.r);assert.equal(b,group.b);
     assert(wins+losses<=tries && (group.a===1||tries===0));
     group.vote={tries,wins,losses};
   }else if(l.startsWith('ROW\t')){
     const [,r,b,id,n,hits,stop,elapsed,end,steps,positions,saved,tokens,times,text]=l.split('\t');
     assert.equal(+r,group.r);assert.equal(+b,group.b);
     const ids=JSON.parse(tokens),ts=JSON.parse(times),q=questions[id];
     assert(ids.length>0&&ids.length===ts.length&&ts[0]>0&&ts.at(-1)<=+end&&+end<=+elapsed);
     assert(ts.every((x,j)=>j===0||x>=ts[j-1]));
     assert(+n+Number(q[3])<=128 && ids.length<=+q[3]);
     assert.equal(stop,ids.length===+q[3]?'limit':'eos');
     group.rows.push({id:+id,n:+n,hits:+hits,stop,ids,ts,text,elapsed:+elapsed,end:+end,steps:+steps,positions:+positions,saved:+saved});
   }
 }
 assert.equal(groups.size,46);
 let count=0;
 for(const g of groups.values()){
   assert.equal(g.arms.length,2);
   const last=g.r?33:11;
   const expected=g.b===0?[]:g.b===last?[1]:questions.filter(q=>(g.r?+q[1]:+q[0])===g.b-1).map(q=>+q[1]);
   const priority=g.r?Math.floor(Math.max(g.b-1,0)/4)%2:g.b%2;
   assert.equal(g.first,priority^Number(name==='reverse'));
   for(const a of g.arms){
     assert.equal(a.trace.length,38);assert(a.vote);
     assert(a.vote.tries<=a.trace[4] && a.trace[1]<=a.trace[0]);
     assert.equal(a.trace[4],sum(a.trace.slice(23)));
     assert.equal(a.trace[6],sum(a.trace.slice(23),(x,i)=>x*(i+1)));
     assert.deepEqual(a.rows.map(r=>r.id),expected);
     count+=a.rows.length;
     if(!g.b)continue;
     const x=a.rows[0];assert(a.rows.every(t=>t.elapsed===x.elapsed&&t.steps===x.steps&&t.positions===x.positions));
     a.tokens=sum(a.rows,r=>r.ids.length);a.us=x.elapsed;a.steps=x.steps;a.pos=x.positions;
     assert(a.vote.wins<=a.trace[18] && a.trace[18]<=a.trace[1]);
     if(a.r===1)assert.equal(a.steps+a.trace[1],a.tokens+Number(x.stop==='eos'));
   }
   const answers=a=>a.rows.map(({id,n,hits,stop,ids,text})=>({id,n,hits,stop,ids,text}));
   assert.deepEqual(answers(g.arms[0]),answers(g.arms[1]),name+' '+g.r+' '+g.b);
 }
 assert.equal(count,132);
 return {name,run:ls[0],ac:[...new Set(ac)],groups:[...groups.values()]};
}
const runs=(partial?['first']:['first','reverse']).map(parse);
function shape(a){
 return a.groups.map(g=>g.arms.map(a=>[a.rows.map(({id,n,hits,stop,ids,steps,positions,saved})=>[id,n,hits,stop,ids,steps,positions,saved]),a.vote,a.trace.filter((_,j)=>j!==13&&j!==14)]));
}
if(!partial)assert.deepEqual(shape(runs[0]),shape(runs[1]));
function metrics(gs,a){
 const batches=gs.map(g=>g.arms[a]),rows=batches.flatMap(b=>b.rows);
 const us=sum(batches,b=>b.us),tokens=sum(batches,b=>b.tokens);
 const times=rows.map(r=>r.ts[0]/1000),rates=batches.map(b=>b.tokens*1e6/b.us);
 const gaps=rows.flatMap(r=>r.ts.slice(1).map((v,i)=>(v-r.ts[i])/1000));
 const stat=k=>sum(batches,b=>b.trace[k]);
 return {batches:batches.length,items:rows.length,tokens,us,tps:f(tokens*1e6/us),min:f(Math.min(...rates)),max:f(Math.max(...rates)),mean:f(avg(rates)),
   firstMs:f(median(times)),p95FirstMs:f(p95(times)),p95GapMs:f(p95(gaps)),p95EndMs:f(p95(rows.map(r=>r.end/1000))),
   steps:sum(batches,b=>b.steps),positions:sum(batches,b=>b.pos),accepted:stat(1),opportunities:stat(2),hints:stat(4),offered:stat(6),
   lookupMs:f(stat(14)/1e6),cpuRows:stat(19),tries:sum(batches,b=>b.vote.tries),wins:sum(batches,b=>b.vote.wins),losses:sum(batches,b=>b.vote.losses),
   priorHiddenAccepted:stat(18)-sum(batches,b=>b.vote.wins),otherAccepted:stat(1)-stat(18),
   hits:sum(rows,r=>r.hits),inputs:[Math.min(...rows.map(r=>r.n)),Math.max(...rows.map(r=>r.n))],limit:rows.filter(r=>r.stop==='limit').length};
}
function pair(gs){
 const [prior,vote]=[0,1].map(a=>metrics(gs,a));
 return {prior,vote,gain:f(pct(prior.us,vote.us)),faster:gs.filter(g=>g.arms[0].us>g.arms[1].us).length};
}
function bootstrap(rows){
 let seed=160916;
 const values=[];
 for(let i=0;i<10000;i++){
   let a=0,b=0;
   for(let j=0;j<rows.length;j++){
     seed=(Math.imul(seed,1664525)+1013904223)>>>0;
     const v=rows[Math.floor(seed/4294967296*rows.length)];
     a+=v.priorUs;b+=v.voteUs;
   }
   values.push(pct(a,b));
 }
 const s=sorted(values);return [f(s[249]),f(s[9749])];
}
const output={setPath,sha:hash(setPath),runs:runs.map(r=>({name:r.name,run:r.run,ac:r.ac}))};
for(const [r,label] of ['mixed','solo'].entries()){
 const n=r?32:10, select=run=>run.groups.filter(g=>g.r===r&&g.b>=1&&g.b<=n);
 const phases=runs.map(run=>pair(select(run))),ref=select(runs[0]);
 const groups=runs.flatMap(select);
 const details=ref.map(g=>{
   const a=groups.filter(y=>y.b===g.b),x=g.arms[0],y=g.arms[1];
   const priorUs=avg(a.map(z=>z.arms[0].us)),voteUs=avg(a.map(z=>z.arms[1].us));
   const bursts=r=>r.ts.reduce((sizes,t,i)=>{
     if(!i||t-r.ts[i-1]>2000)sizes.push(1);else sizes[sizes.length-1]++;
     return sizes;
   },[]);
   const groupsByTime=r?[bursts(x.rows[0]),bursts(y.rows[0])]:null;
   return {batch:g.b,ids:x.rows.map(e=>e.id),inputs:x.rows.map(e=>e.n),tokens:x.tokens,priorUs,voteUs,gain:f(pct(priorUs,voteUs)),steps:[x.steps,y.steps],
    groupsByTime,accepted:[x.trace[1],y.trace[1]],priorHiddenAccepted:[x.trace[18],y.trace[18]-y.vote.wins],otherAccepted:[x.trace[1]-x.trace[18],y.trace[1]-y.trace[18]],
    positions:[x.pos,y.pos],...y.vote};
 });
 const priorFirst=pair(groups.filter(g=>g.first===0)).gain,voteFirst=pair(groups.filter(g=>g.first===1)).gain;
 const bySize={};
 const selectKey=g=>r?questions[g.b-1][4]:String(g.arms[0].rows.length);
 for(const k of new Set(groups.map(selectKey)))bySize[k]=pair(groups.filter(g=>selectKey(g)===k));
 const all=pair(groups);
 const stratum=fn=>{const a=details.filter(fn);if(!a.length)return null;return {count:a.length,gain:f(pct(sum(a,x=>x.priorUs),sum(a,x=>x.voteUs)))}};
 const signal={changed:stratum(x=>x.tries>0),noVote:stratum(x=>x.tries===0),faster:details.filter(x=>x.voteUs<x.priorUs).length,stepsDown:details.filter(x=>x.steps[1]<x.steps[0]).length,stepsUp:details.filter(x=>x.steps[1]>x.steps[0]).length};
 const interval=bootstrap(details),replay=pair(runs.flatMap(run=>run.groups.filter(g=>g.r===r&&g.b===n+1)));
 output[label]={phases,all,priorFirst,voteFirst,interval,signal,bySize,replay,details};
 console.log(label,'gain',all.gain,'interval',interval,'per pass',phases.map(p=>p.gain),'by order',priorFirst,voteFirst);
 console.log('prior',JSON.stringify(all.prior));console.log('vote',JSON.stringify(all.vote));
 console.log('per-set',JSON.stringify(signal));
}
if(!partial&&process.argv.includes('--save'))fs.writeFileSync(file('summary.json'),JSON.stringify(output,null,2)+'\n',{flag:'wx'});
if(!partial&&fs.existsSync(file('summary.json')))assert.deepEqual(output,JSON.parse(fs.readFileSync(file('summary.json'),'utf8')));
