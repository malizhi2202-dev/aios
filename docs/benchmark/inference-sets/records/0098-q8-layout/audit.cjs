// From the repository root. Throws if any supplied run is incomplete or the
// inputs, token IDs, stop reasons, active flags or measured batch sizes differ.
const fs=require('node:fs'), assert=require('node:assert/strict'), crypto=require('node:crypto');
const read=f=>fs.readFileSync(__dirname+'/'+f,'utf8').trim().split(/\r?\n/);
const rawBase=read('base1_1.txt'), base=JSON.parse(rawBase[0]);
const set=read('../../0098-layout.tsv').slice(1);
assert.deepEqual(set.slice(0,32),read('short.tsv').slice(1));
const sum=a=>a.reduce((a,b)=>a+b,0);
const perc=(a,p=.5)=>a.slice().sort((a,b)=>a-b)[Math.ceil(a.length*p)-1];
const val=(l,k)=>{const m=l.match(new RegExp('\\b'+k+'=([\\d.]+)'));assert(m,k);return +m[1]};
const sig=l=>l.replace(/ ttft=.* tokens=/,' ');
const mean=a=>sum(a)/a.length;
const paired=process.argv[2]==='--shared';
const tags=process.argv.slice(paired?3:2);
assert(tags.length && new Set(tags).size===tags.length);
if(paired)assert.deepEqual(tags,['pair1_1','mix1_3','mix1_4','pair1_2']);
const controlMode=paired?'pair':'base';
const frozen=new Map(read('freeze.sha256').map(line=>{
 const [hash,file]=line.split('  ');
 return [file.replaceAll('\\','/').replace(/^\.\//,''),hash.toLowerCase()];
}));
const buckets={},runs={},totals={},ref={},rounds={};
function parse(tag){
 const [,mode,w,round]=tag.match(/^(base|pack|more|share|swap|mix|pair)([1248])_(\d+)$/);
 const width=+w,n=width===1?34:32,count=n/width;
 const raw=read(tag+'.txt'),header=JSON.parse(raw[0]),end=JSON.parse(raw.at(-1));
 assert.equal(end.tag,tag);assert.equal(end.status,0);
 for(const f of ['output/aios-lab/release/aios-lab.exe','output/aios-lab/release/aios_dx12.dll']){
   assert.equal(header.hashes[f],frozen.get(f));
 }
 const get=k=>raw.filter(l=>l.startsWith(k+'='));
 const gen=k=>get(k).filter(l=>l.includes(' stage=gen '));
 const q=get('done'),requests=get('request'),waves=get('wave'),phase=get('phase');
 const cores=gen('core'),moes=gen('moe'),schedules=get('schedule');
 const together=['share','mix'].includes(mode),swap=['swap','mix','pair'].includes(mode);
 const compact=['pack','more','mix','pair'].includes(mode);
 const k=compact && mode!=='pack'?42:39;
 const old=JSON.parse(read('../0097-q8-mtp/base1_1.txt')[0]);
 assert.deepEqual(header.opts,{...old.opts,AIOS_CPU_WAVE:w,AIOS_Q4_THREADS:width===8?'12':'10',
   AIOS_LAB_COLD_FUSE:width===8?'decode':'0',AIOS_LAB_HOT_K:String(k),AIOS_LAB_MTP_BATCH:'1',
   AIOS_LAB_Q8_SLOTS:'104',AIOS_LAB_Q8_COMPACT:String(+compact),AIOS_DX_VERIFY:'0',
   AIOS_LAB_Q8_TOGETHER:String(+together),AIOS_LAB_Q8_SWAP:String(+swap)});
 for(const [f,h] of Object.entries(header.hashes)){
   if(f.endsWith('short.tsv')||f.endsWith('0098-layout.tsv')||f.endsWith('.cjs')){
     assert.equal(crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex'),h);
   }else assert.equal(h,base.hashes[f]);
 }
 assert.match(get('waves')[0],/wfmt=Q8 .*cap=104 residual=false .*mtp=true kv=fp32 .*vnni=Q16 .*joint=true/);
 assert.match(get('dense_calls')[0],/overlap=true/);
 assert.match(get('mtp_batch')[0],/kv_only=[1-9]\d* verify=false/);
 assert.equal(val(get('hot_k')[0],'hot_k'),k);
 assert.equal(val(get('hot_k')[0],'hot_mib'),k*(compact?127.5:135));
 assert(get('hot_k')[0].endsWith('compact='+compact));
 assert.equal(get('state_swap').length,swap?count:0);
 assert.equal(get('shared_cpu').length,together?count:0);
 for(const a of [waves,phase,cores,moes,schedules])assert.equal(a.length,count);
 assert.deepEqual(requests,rawBase.filter(l=>l.startsWith('request=')).slice(0,n));
 assert.deepEqual(q.map(sig),rawBase.filter(l=>l.startsWith('done=')).slice(0,n).map(sig));
 const data=waves.map((l,i)=>{
   const core=cores[i],p=phase[i],moe=moes[i];
   assert.equal(val(schedules[i],'threads'),width===8?12:10);
   assert.equal(val(l,'lanes'),width);assert.equal(val(l,'wave'),i);
   const a=q.slice(i*width,(i+1)*width);
   const delays=Array.from(l.matchAll(/\(([\d.]+), (\d+), (\d+), (\d+)\)/g),m=>m.slice(1).map(Number)).slice(1);
   const n=val(l,'decoded'),seconds=val(l,'last')-val(l,'first');
   assert(Math.abs(sum(delays.map(d=>d[0]))-1000*seconds)<.001);
   assert.equal(val(core,'calls'),delays.length);
   assert.equal(val(core,'rows'),sum(delays.map(d=>d[1]+d[2])));
   assert.equal(val(l,'accepted'),sum(delays.map(d=>d[3])));
   assert.equal(n,sum(a.map(d=>val(d,'output')-1)));
   a.forEach((d,j)=>{
     const id=i*width+j, limit=+set[id].split('\t')[3],tokens=JSON.parse(d.split(' tokens=')[1]);
     assert.equal(val(d,'done'),id);assert.equal(val(requests[id],'limit'),limit);
     assert.equal(tokens.length,val(d,'output'));assert.equal(val(d,'input'),JSON.parse(requests[id].split(' ids=')[1]).length);
     assert(d.includes('stop=eos')?[248044,248046].includes(tokens.at(-1)):tokens.length===limit&&d.includes('stop=limit'));
   });
   const miss=val(p,'gen_miss'),hits=val(moe,'hits'),saves=val(core,'snapshots');
   assert.equal(val(moe,'cold')+val(p,'gen_fuse'),miss);
   assert.equal(val(p,'gen_fuse'),width===8?miss:0);
   if(swap)assert.equal(val(get('state_swap')[i],'saves'),saves);
   return {a,n,seconds,total:val(l,'last'),dt:delays.map(d=>d[0]),hits,miss,saves,
     zero:delays.filter(d=>d[2] && d[3]===0).length,
     partial:delays.filter(d=>d[3]>0 && d[3]<d[2]).length,
     full:delays.filter(d=>d[2] && d[3]===d[2]).length,
     pre:val(p,'pre_miss'),rows:val(core,'rows'),accepted:val(l,'accepted'),attempted:val(l,'attempted'),
     together:together?val(get('shared_cpu')[i],'batches'):0,
     joint:together?val(get('shared_cpu')[i],'joint_ms'):0,
     moe:val(p,'gen_moe'),draft:val(p,'gen_draft'),wait:val(p,'gen_wait'),hot:val(p,'gen_hot'),
     save:val(core,'save')/1e6,state:val(core,'state')/1e6,prep:val(core,'prep')/1e6};
 });
 const pick=({rows,n,accepted,attempted,saves})=>[rows,n,accepted,attempted,saves];
 if(!ref[w]){assert.equal(mode,controlMode);ref[w]=data;}
 assert.deepEqual(data.map(pick),ref[w].map(pick));
 const csv=read(tag+'.csv').map(l=>l.split(',').map(Number)).filter(a=>a.length===5&&a[2]>0&&Number.isFinite(a[1]));
 assert(csv.length>0);
 const group=mode+w;
 (buckets[group]??=[]).push(...data);
 const peak=get('peak_bytes');
 const metrics={...stats(data),cpu:val(peak.at(-1),'cpu_ms')/end.wall/320,gpu:mean(csv.map(a=>a[1])),
   rss:Math.max(...peak.map(l=>val(l,'peak_bytes')))/1048576,vram:Math.max(...csv.map(a=>a[2])),
   load:val(get('waves')[0],'load_ms'),wall:end.wall};
 runs[tag]=metrics;
 (rounds[group]??=[]).push({round,tps:metrics.tps,data});
}
function stats(data){
 const S=k=>sum(data.map(r=>r[k])),n=S('n'),a=data.flatMap(r=>r.a);
 const lane=d=>(val(d,'output')-1)/(val(d,'total')-val(d,'ttft'));
 const tps=rows=>sum(rows.map(d=>d.n))/sum(rows.map(d=>d.seconds));
 const result={requests:a.length,n,tps:tps(data),e2e:(n+a.length)/S('total'),medianLane:perc(a.map(lane)),
   ttft:perc(a.map(l=>val(l,'ttft')))*1000,ttft95:perc(a.map(l=>val(l,'ttft')),.95)*1000,
   gap95:perc(data.flatMap(r=>r.dt),.95),input:[Math.min(...a.map(l=>val(l,'input'))),Math.max(...a.map(l=>val(l,'input')))],
   hits:S('hits'),miss:S('miss'),cpuHit:100*S('hits')/(S('hits')+S('miss')),coldMiB:3.1875*S('miss')/n,
   preMiss:S('pre'),saves:S('saves'),together:S('together'),accepted:S('accepted'),attempted:S('attempted'),
   allRejected:S('zero'),someRejected:S('partial'),allAccepted:S('full'),
   ...Object.fromEntries(['moe','wait','hot','draft','save','prep','state','joint'].map(k=>[k,S(k)/n]))};
 if(data[0].a.length===1){
   result.short=tps(data.filter((_,i)=>i%34<32));
   result.long=tps(data.filter((_,i)=>i%34>=32));
 }
 return result;
}
for(const tag of tags)parse(tag);
for(const [key,data] of Object.entries(buckets)){
 const result=stats(data),control=totals[controlMode+key.at(-1)]||result;
 result.pct=100*(result.tps/control.tps-1);
 result.rounds=rounds[key].map(d=>d.tps);
 const controls=rounds[controlMode+key.at(-1)];
 const pairs=rounds[key].map(({round,data,tps})=>{
   const index=paired && key==='mix1'?String(+round-2):round;
   const baseline=controls.find(c=>c.round===index);
   if(!baseline)return null;
   return {round,pct:100*(tps/baseline.tps-1),
     fasterWaves:data.filter((d,i)=>d.seconds<baseline.data[i].seconds).length,
     slowerWaves:data.filter((d,i)=>d.seconds>baseline.data[i].seconds).length};
 });
 result.pairs=pairs;
 totals[key]=result;
}
console.log(JSON.stringify({runs,totals},(_,v)=>typeof v==='number'?+v.toFixed(5):v,2));
