const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto'),path=require('node:path');
const root=process.argv[2]||'output/cpu-tiles';

const partial=process.argv.includes('--partial');
const exists=f=>fs.existsSync(root+'/'+f);
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n').trim();
const get=f=>read(root+'/'+f);
const hash=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const tag='fresh';
const set=get(tag+'/set.txt');
assert.equal(hash(set),hash(root+'/'+tag+'/set.tsv'));
const normalize=q=>q.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]/gu,'');
const parse=f=>read(f).split('\n').slice(1).map(l=>l.split('\t'));
const prior=fs.readdirSync(path.dirname(set)).filter(f=>f.endsWith('.tsv')&&f<path.basename(set)).flatMap(f=>parse(path.dirname(set)+'/'+f));
const seen=new Set(prior.map(q=>normalize(q[6])));
const qs=parse(set);
assert.equal(qs.length,32);
qs.forEach((r,i)=>{assert(+r[1]===i&&Buffer.byteLength(r[6])<=128&&!seen.has(normalize(r[6])));seen.add(normalize(r[6]));});
const gold=require('../../docs/benchmark/results.json').runs.filter(r=>r.backend==='cpu');
const sum=a=>a.reduce((s,t)=>s+t,0);
const pct=(a,p=.5)=>a.length?[...a].sort((x,y)=>x-y)[Math.ceil(a.length*p)-1]:null;
const speed=(t,us)=>1e6*t/us;
const signature=r=>[r.ws,r.input,r.eos,r.ids,r.text];
const reference=new Map(),byCell=new Map(),groups=new Map();
const data={set,previous:prior.length,fixed:0,setCompared:0,tokens:0,warm:0,probes:0,mismatches:[],cells:[],resources:[]};
function readBlock(str,stage,arm){
 const [line,...lines]=str.trim().split('\n');const [tag,cmd,...v]=line.split('\t');assert.equal(tag,'CASE');
 const [kind,cs,ns]=cmd.split(' '),c=+cs,n=+ns;
 const [us,forwards,positions,offered,accepted,cpuRows,peak,hits]=v.map(Number);
 assert(peak===c&&cpuRows>0);
 let head=null,tiles=null,probe=null; const steps=[],rows=[];
 for(const line of lines){
   const [type,...z]=line.split('\t');
   if(type==='HEAD')head=z.map(Number);
   else if(type==='TILES')tiles=z.map(Number);
   else if(type==='MATRIX')probe=JSON.parse(z[0]);
   else if(type==='STEP')steps.push(JSON.parse(z[0]));
   else {
    assert.equal(type,'ROW');assert.equal(z.length,10);
    const [id,ws,input,hit,start,end]=z.slice(0,6).map(Number),eos=z[6]==='true',ids=JSON.parse(z[7]),ts=JSON.parse(z[8]),text=z[9];
    assert.equal(id,rows.length);
    const q=qs[id%32],limit=kind==='set'?+q[3]:kind==='warm'?8:64;
    assert.equal(ws,kind==='set'?+q[2]+1000*Math.floor(id/32):kind==='warm'?100+id:1+id);
    assert(ids.length<=limit&&eos===(ids.length<limit)&&input>0&&input+limit<=128);
    assert(ts.length===ids.length&&end<=us&&ts.every((t,k)=>t>= (k?ts[k-1]:start)&&t<=end));
    const r={id,ws,input,hit,eos,ids,text,start,end,ts,first:(ts[0]-start)/1000,elapsed:(end-start)/1000,gaps:ts.slice(1).map((t,k)=>(t-ts[k])/1000)};
    rows.push(r);
    if(kind!=='set'){
       const ref=gold.find(x=>x.n===Math.min(c,8)&&x.idx===id%8&&x.r===(kind==='warm'?0:1));
       assert.deepEqual(ids,ref.ids,stage+arm+cmd+id);
       if(kind==='warm')data.warm++;else if(stage!=='audit')data.fixed++;
    }
    const key=kind+' '+id% (kind==='set'?32:8);
    if(!reference.has(key))reference.set(key,r);
    const base=reference.get(key);
    if(JSON.stringify([r.ids,r.eos,r.input,r.text])!==JSON.stringify([base.ids,base.eos,base.input,base.text])){
        data.mismatches.push([stage,arm,cmd,id]);
    }
    if(stage==='confirm'||stage==='audit')data.probes++;
    else if(kind!=='warm'){
       if(kind==='set'&&!(arm==='main'&&r===base))data.setCompared++;
       data.tokens+=ids.length;
    }
   }
 }
 assert.equal(n,rows.length);assert.equal(hits,sum(rows.map(r=>r.hit)));
 assert.deepEqual([1,2,3,4].map(i=>sum(steps.map(a=>a[i]))),[positions,offered,accepted,forwards]);
 let sent=0,finished=0,ei=0;
 const ends=rows.map(r=>r.end).sort((x,y)=>x-y);
 for(const a of steps){
   const [live,count,prop,acc,f,mix,t0,t1]=a;
   assert(live===Math.min(n-finished,c)&&t0<=t1&&t1<=us&&count<=64&&acc<=prop&&f===1&&mix<=1);
   while(sent<finished+live)assert(rows[sent++].start<=t0);
   while(ei<n&&ends[ei]<=t1){assert(ends[ei]>=t0);ei++;}
   finished=ei;
 }
 assert.equal(finished,n);
 if(probe){
    assert.equal(probe.length,36);
    for(const [all,other,eq,diff] of probe)assert(all===positions&&other<=all&&eq<=other&&diff<=eq);
 }
 const t=sum(rows.map(r=>r.ids.length));
 const fingerprint=crypto.createHash('sha256').update(JSON.stringify([rows.map(r=>[signature(r),r.hit]),steps.map(a=>a.slice(0,6)),tiles])).digest('hex');
 const match=(arm==='main'?'main':'flow')+' '+cmd;
 if(byCell.has(match))assert.equal(fingerprint,byCell.get(match),match);
 else byCell.set(match,fingerprint);
 return {stage,arm,kind,c,n,cmd,us,forwards,positions,offered,accepted,cpuRows,hits,t,steps,rows,head,tiles,probe,tps:speed(t,us)};
}

function latency(rows){
 const l=key=>rows.map(r=>r[key]);
 const generated=sum(rows.map(r=>r.ids.length)),busyMs=sum(l('elapsed'));
 return {count:rows.length,ttft:pct(l('first')),ttft95:pct(l('first'),.95),p95:pct(l('elapsed'),.95),
  generated,busyMs,perBusySlot:busyMs?1000*generated/busyMs:null,
  gap95:pct(rows.flatMap(r=>r.gaps),.95),max:pct(l('elapsed'),1)};
}
const {arms,rotations,plan}=require('./plan.cjs');
const prompts=get('fresh/prompts.tsv').split('\n').map(x=>x.split(' ').map(Number));
const phases=JSON.parse(get('fresh/plan.json'));

assert.deepEqual(phases,plan);
assert.deepEqual(phases.map(x=>x.arm),rotations.flat().map(i=>arms[i]));
const order=get('fresh/order.tsv').split('\n').map(s=>s.split('\t'));
const expected=phases.flatMap(({arm,round,commands},i)=>{
 assert.equal(round,Math.floor(i/arms.length));
 assert.deepEqual(commands,['warm 8 8','set 1 32','set 4 32','set 8 160',...(arm==='main'?[]:['set 48 160','set 64 160'])]);
 return commands.map(c=>[arm,c,round]);
});
assert.deepEqual(order.map(([id,time,arm,cmd,tps,totals,r],i)=>{assert.equal(+id,i);return [arm,cmd,+r]}),expected.slice(0,order.length));
if(!partial){
 assert.equal(order.length,208);
 const events=get('fresh/events.txt').split('\n').map(x=>x.split(' '));
 assert.equal(events.length,72);
 assert(get('fresh.time').includes('exit=0'));
 const samples=get('fresh.csv').split('\n').slice(1).map(s=>s.split(','));
 for(const [i,x] of phases.entries()){
  const key=x.arm+x.round,st=events[i*2],end=events[i*2+1];
  assert.deepEqual(st.slice(0,2),['start',key]);assert.deepEqual(end.slice(0,3),['exit',key,'0']);
  assert(Date.parse(end[3])>=Date.parse(st[3])&&(!i||Date.parse(st[3])>=Date.parse(events[2*i-1][3])));
  const v=samples.filter(a=>a[1]===key);assert(v.length&&v.every(a=>a[2]===st[2]));
  data.resources.push({arm:x.arm,round:x.round,peak:Math.max(...v.map(a=>+a[5])),private:Math.max(...v.map(a=>+a[6])),cpu:Math.max(...v.map(a=>+a[3])),ac:[...new Set(v.map(a=>a[7]))]});
 }
}
for(const arm of arms){
 const jobs=order.filter(a=>a[2]===arm);
 if(!jobs.length)continue;
 const tune=['main','route'].includes(arm)?[]:get('fresh/'+arm+'.err').split('\n').filter(s=>s.startsWith('TUNE ')).map(s=>{
   const fields=s.match(/^TUNE (\d+) (\[.*?\]) (\[.*?\]) (\d+) (\[.*?\])$/);assert(fields,s);
   const [keys,used,last,commits,counts]=fields.slice(1).map(x=>JSON.parse(x));
   assert.equal(counts.length,9);
   if(arm==='off')assert.equal(sum(counts),0);
   if(arm==='att')assert.equal(counts[1],0);
   if(arm==='ffn')assert.equal(counts[0],0);
   if(!['joint','share'].includes(arm))assert.equal(counts[4]+counts[5],0);
   if(!['joint','learn'].includes(arm))assert.equal(keys,0);
   return {keys,used,last,commits,counts};
 });
 if(!partial&&!['main','route'].includes(arm))assert.equal(tune.length,jobs.length);
 const logs=get('fresh/'+arm+'.log').split(/^END$/m).slice(0,-1);
 if(!partial){
  assert.equal(logs.length,jobs.length);
  const err=get('fresh/'+arm+'.err'),bytes=2545867520;
  for(const label of ['cpu_threads=12 small_batch_cap=8 caller_pinned=true','repacked_isa=avx512vnni cpu_forecast=3','repacked_bytes: '+bytes,'gpu_rows: 0',...(arm==='route'?['FFN_PIPE=base flags=0','route_enabled entries=10366']:arm==='main'?[]:['TILE_MODE='+arm])]){
    assert.equal(err.split(label).length,5,arm+' '+label);
  }
 }
 for(const [i,block] of logs.slice(0,jobs.length).entries()){
   const clean=block.trimStart();
   assert.equal(clean.startsWith('READY\n'),jobs[i][3]==='warm 8 8');
   const r=readBlock(clean.replace(/^READY\n/,''),tag,arm);
   assert.equal(r.cmd,jobs[i][3]);assert.equal(r.tps.toFixed(2),jobs[i][4]);
   if(r.kind==='warm')continue;
   const key=arm+' '+r.cmd;
   if(!groups.has(key))groups.set(key,[]);
   r.tune=tune[i]||null;groups.get(key).push(r);
 }
}
for(const [key,list] of groups){
 if(!partial)assert.equal(list.length,4);
 const r=list[0],{stage,arm,kind,c,n,t,forwards,positions,offered,accepted,cpuRows,hits,tiles,probe}=r;
 const rows=list.flatMap(z=>z.rows),steps=list.flatMap(z=>z.steps),full=steps.filter(a=>a[0]===c);
 const tps=speed(t*list.length,sum(list.map(z=>z.us)));
 // The active queue is full until the last step that could replenish all slots.
 // Account for initial submission and refills, not just time inside s.step().
 const intervals=list.map(z=>{
    const count=z.steps.filter(a=>a[0]===c).length;
    assert(count>0&&z.steps.slice(0,count).every(a=>a[0]===c));
    const cutoff=z.steps[count-1][7];
    const tokens=sum(z.rows.map(x=>x.ts.filter(ts=>ts<=cutoff).length));
    const steady=z.steps.slice(0,count).filter(a=>a[0]===c);
    return {count,cutoff,tokens,tps:speed(tokens,cutoff),active:steady.length};
 });
 const first=intervals[0];
 assert(intervals.every(a=>a.count===first.count&&a.tokens===first.tokens));
 const busyUs=sum(intervals.map(x=>x.cutoff)),totalUs=sum(list.map(z=>z.us));
 const loaded={rounds:intervals.map(x=>x.tps),steps:first.count,tokens:first.tokens,seconds:busyUs/list.length/1e6,share:busyUs/totalUs,
    tps:speed(first.tokens*list.length,busyUs),tailTps:first.tokens<t?speed((t-first.tokens)*list.length,totalUs-busyUs):null};
 const shape=Array.from({length:65},()=>0);
 for(const a of r.steps)shape[a[1]]++;
 const tuning=list.map(x=>x.tune);
 const passes=arm==='share'?require('./passes.cjs')(shape):null;
 if(!partial&&passes)for(const rec of tuning)assert.deepEqual(rec.counts.slice(4,6),passes.calls);
 if(!partial&&['share','learn','joint'].includes(arm)&&c>=48){
    for(const rec of tuning){
        if(arm!=='share')assert(rec.commits>0);
        if(arm!=='learn')assert(rec.counts[4]+rec.counts[5]>0);
    }
 }
 const def={stage,arm,kind,c,n,t,forwards,positions,offered,accepted,cpuRows,hits,tiles,probe,tps,
   loaded,shape,tuning,passes,rounds:list.map(z=>z.tps),latency:latency(rows),cold:latency(rows.filter(r=>r.hit===0)),cached:latency(rows.filter(r=>r.hit>0)),
   firstCycle:latency(rows.filter(r=>r.id<32)),otherCycles:latency(rows.filter(r=>r.id>=32)),
   stepMs:sum(list.map(z=>z.us))/1000/steps.length,medianStep:pct(steps.map(a=>a[7]-a[6]))/1000,
   peakStep:Math.max(...steps.map(a=>a[7]-a[6]))/1000,
   liveSteps:full.length/list.length,liveMs:sum(full.map(a=>a[7]-a[6]))/1000/full.length,
   headMs:r.head?sum(list.map(z=>z.head[0]))/1e6/list.length:0,hidden:r.head?.slice(1)||null};
 if(kind==='set'){
   def.short=latency(rows.filter(r=>+qs[r.id%32][3]===16));def.long=latency(rows.filter(r=>+qs[r.id%32][3]===64));
   const grouped=i=>Object.fromEntries([...new Set(qs.map(q=>q[i]))].map(k=>[k,latency(rows.filter(r=>qs[r.id%32][i]===k))]));
   def.byScene=grouped(5);def.byLimit=grouped(3);
   def.perQuestion=qs.map((q,id)=>latency(rows.filter(r=>r.id%32===id)));
 }
 data.cells.push(def);
 console.log(key,tps.toFixed(2),def.rounds.map(z=>z.toFixed(2)).join('/'),loaded.tps.toFixed(2),loaded.steps,forwards);
}
data.inputs=[...reference.entries()].filter(([k])=>k.startsWith('set')).map(([k,r])=>[k,r.input,r.ids.length,r.eos]);
console.log('fixed',data.fixed,'set pairs',data.setCompared,'tokens',data.tokens,'probes',data.probes,'warm',data.warm,'mismatches',data.mismatches.length);
if(data.mismatches.length)console.log(data.mismatches.slice(0,3));
if(!partial){
 assert.equal(data.mismatches.length,0,'output mismatches');
 assert.equal(data.inputs.length,32);assert.equal(data.cells.length,43);
 assert.equal(data.fixed,0);assert.equal(data.setCompared,18272);assert.equal(data.probes,0);assert.equal(data.warm,288);
 assert.deepEqual(data.inputs.map(x=>x[1]),prompts.map(x=>x.length));
 const summary=tag+'-summary.json';
 if(process.argv.includes('--save'))fs.writeFileSync(root+'/'+summary,JSON.stringify(data,null,2)+'\n',{flag:'wx'});
 if(exists(summary))assert.deepEqual(data,JSON.parse(get(summary)));
}
