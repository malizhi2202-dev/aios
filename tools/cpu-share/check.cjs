const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto'),path=require('node:path');
const root=process.argv[2]||'docs/benchmark/inference-sets/records/0020-cpu-share';
const partial=process.argv.includes('--partial');
const exists=f=>fs.existsSync(root+'/'+f);
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n').trim();
const get=f=>read(root+'/'+f);
const hash=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const second=process.argv.includes('--holdout')||root.endsWith('0021-cpu-share');
const set=get(second?'holdout/set.txt':'formal/set.txt');
assert.equal(hash(set),hash(root+(second?'/holdout/set.tsv':'/set.tsv')));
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
 const match=arm+' '+cmd;
 if(byCell.has(match))assert.equal(fingerprint,byCell.get(match),match);
 else byCell.set(match,fingerprint);
 return {stage,arm,kind,c,n,cmd,us,forwards,positions,offered,accepted,cpuRows,hits,t,steps,rows,head,tiles,probe,tps:speed(t,us)};
}

function latency(rows){
 const l=key=>rows.map(r=>r[key]);
 return {count:rows.length,ttft:pct(l('first')),ttft95:pct(l('first'),.95),p95:pct(l('elapsed'),.95),
  gap95:pct(rows.flatMap(r=>r.gaps),.95),max:pct(l('elapsed'),1)};
}
for(const stage of second?['holdout']:['pilot','ablate','audit','formal','confirm']){
 if(partial&&!exists(stage+'/order.tsv'))continue;
 const order=get(stage+'/order.tsv').split('\n').map(l=>l.split('\t'));
 const events=get(stage+'/events.txt');
 if(!partial)assert.equal(order.length,{pilot:18,ablate:10,audit:4,formal:38,confirm:5,holdout:38}[stage]);
 for(const arm of new Set(order.map(a=>a[2]))){
   const queue=order.filter(a=>a[2]===arm);
   const logs=get(stage+'/'+arm+'.log').split(/^END$/m).slice(0,-1);
   if(!partial){
     assert.equal(logs.length,queue.length);
     assert(events.includes('exit '+arm+' 0'));
     const err=get(stage+'/'+arm+'.err');
     for(const tag of ['cpu_threads=12 small_batch_cap=8 caller_pinned=true','repacked_isa=avx512vnni cpu_forecast=3','repacked_bytes: 2545867520','gpu_rows: 0'])assert(err.includes(tag));
   }
   for(const [i,s] of logs.entries()){
    const run=readBlock(s.replace(/^READY\n/,''),stage,arm);
    if(queue[i]){
     assert.equal(run.cmd,queue[i][3]);assert.equal(run.tps.toFixed(2),queue[i][4]);
    }
    if(run.kind==='warm')continue;
    const key=stage+' '+arm+' '+run.cmd;
    if(!groups.has(key))groups.set(key,[]);
    groups.get(key).push(run);
   }
 }
 if(!partial&&['formal','confirm','holdout'].includes(stage)){
  assert(get(stage+'.time').includes('exit=0'));
  const samples=get(stage+'.csv').split('\n').slice(1).map(s=>s.split(','));
  for(const k of new Set(order.map(a=>a[2]))){
   const part=samples.filter(s=>s[1]===k);
   assert(part.length>0);
   data.resources.push({stage,arm:k,peak:Math.max(...part.map(a=>+a[5])),private:Math.max(...part.map(a=>+a[6])),cpu:Math.max(...part.map(a=>+a[3])),ac:[...new Set(part.map(a=>a[7]))]});
  }
 }
}
for(const [key,list] of groups){
 const r=list[0],{stage,arm,kind,c,n,t,forwards,positions,offered,accepted,cpuRows,hits,tiles,probe}=r;
 const rows=list.flatMap(z=>z.rows),steps=list.flatMap(z=>z.steps),full=steps.filter(a=>a[0]===c);
 const tps=speed(t*list.length,sum(list.map(z=>z.us)));
 const def={stage,arm,kind,c,n,t,forwards,positions,offered,accepted,cpuRows,hits,tiles,probe,tps,
   rounds:list.map(z=>z.tps),latency:latency(rows),cold:latency(rows.filter(r=>r.hit===0)),cached:latency(rows.filter(r=>r.hit>0)),
   firstCycle:latency(rows.filter(r=>r.id<32)),otherCycles:latency(rows.filter(r=>r.id>=32)),
   stepMs:sum(list.map(z=>z.us))/1000/steps.length,medianStep:pct(steps.map(a=>a[7]-a[6]))/1000,
   peakStep:Math.max(...steps.map(a=>a[7]-a[6]))/1000,
   liveSteps:full.length/list.length,liveMs:sum(full.map(a=>a[7]-a[6]))/1000/full.length,
   headMs:r.head?sum(list.map(z=>z.head[0]))/1e6/list.length:0,hidden:r.head?.slice(1)||null};
 if(kind==='set'){
   def.short=latency(rows.filter(r=>+qs[r.id%32][3]===16));def.long=latency(rows.filter(r=>+qs[r.id%32][3]===64));
   def.perQuestion=qs.map((q,id)=>latency(rows.filter(r=>r.id%32===id)));
 }
 data.cells.push(def);
 console.log(key,tps.toFixed(2),def.rounds.map(z=>z.toFixed(2)).join('/'),forwards,positions,def.stepMs.toFixed(2),def.headMs.toFixed(2),tiles||'',probe?.[0]||'');
}
data.inputs=[...reference.entries()].filter(([k])=>k.startsWith('set')).map(([k,r])=>[k,r.input,r.ids.length,r.eos]);
console.log('fixed',data.fixed,'set pairs',data.setCompared,'tokens',data.tokens,'probes',data.probes,'warm',data.warm,'mismatches',data.mismatches.length);
if(data.mismatches.length)console.log(data.mismatches.slice(0,3));
if(!partial){
 assert.equal(data.mismatches.length,0,'output mismatches');
 assert.equal(data.inputs.length,32);assert.equal(data.cells.length,second?19:34);
 assert.equal(data.fixed,second?72:216);assert.equal(data.setCompared,1600);assert.equal(data.probes,second?0:396);assert.equal(data.warm,second?24:72);
 const summary=second?'holdout-summary.json':'summary.json';
 if(process.argv.includes('--save'))fs.writeFileSync(root+'/'+summary,JSON.stringify(data,null,2)+'\n',{flag:'wx'});
 if(exists(summary))assert.deepEqual(data,JSON.parse(get(summary)));
}
