// Use the actual emission time of each ROW, never include startup or weight repacking.
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
const dir=process.argv[2]||'docs/benchmark/records/sky-power-20261217';
const partial=process.argv.includes('--partial');
const file=f=>path.join(dir,f);
const lines=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const fmt=n=>n===null?'-':+n.toFixed(3);
const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
const med=a=>{const z=a.slice().sort((x,y)=>x-y);assert(z.length);return (z[(z.length-1)>>1]+z[z.length>>1])/2};
const reference=lines('docs/benchmark/records/sky-replay-20261217/historical-cpu.log').filter(l=>l.startsWith('ROW\tcpu\t1\t')).map(l=>l.split('\t'));
assert.equal(reference.length,8);
const meter=lines(file('energy.csv')).slice(1).map(l=>{
 const [wall,e,ms,base,ac,coreTime,busy,other,mhz,limit,flags,park,irq]=l.split(',');
 return {wall:+wall,e:+e,ms:+ms,base:+base,ac,coreTime:+coreTime,busy:+busy,other:+other,mhz:+mhz,limit:+limit,flags:+flags,park:+park,irq:+irq};
});
const offset=med(meter.map(m=>m.wall-m.ms));
const chunks=[];
for(let j=1;j<meter.length;j++){
 const a=meter[j-1],b=meter[j];
 assert(b.e>a.e && b.ms>a.ms && b.base>a.base);
 const watts=(b.e-a.e)*3.6e-6/(b.ms-a.ms);
 const pdh=(b.e-a.e)*.001/(b.base-a.base);
 assert(Math.abs(watts/pdh-1)<.01);
 chunks.push({a:a.ms+offset,b:b.ms+offset,watts});
}
function overlap(a,b,left,right){return Math.max(0,Math.min(right,b)-Math.max(left,a))}
function power(a,b){
 let energy=0,time=0;
 for(const x of chunks){const dt=overlap(a,b,x.a,x.b);time+=dt;energy+=dt*x.watts/1000}
 assert(Math.abs(time-(b-a))<1,'meter coverage');
 const m=meter.filter(x=>x.coreTime>=a&&x.coreTime<b);
 assert(m.length,'frequency coverage');
 return {w:energy*1000/time,j:energy,mhz:avg(m.map(v=>v.mhz)),busy:avg(m.map(v=>v.busy))/8,other:avg(m.map(v=>v.other))/100,irq:avg(m.map(v=>v.irq))/100};
}
function reader(id,n){
 const text=lines(file(id+'.tsv'));
 const [header,t,mode,kib,count]=text.shift().split('\t');
 assert(header==='READY' && +count===n);
 assert.equal(+kib,id.includes('cache')?512:131072);
 assert.equal(mode,n===2?'load':'probe');
 const rr=text.map(l=>{const [tag,core,start,end,bytes]=l.split('\t');
  assert(tag==='READ' && +end>+start && +bytes>0 && +bytes%(1024*+kib)===0);
  return {id:+core,a:+start,b:+end,bytes:+bytes}});
 assert.deepEqual([...new Set(rr.map(r=>r.id))],n===2?[12,28]:[0,16,2,18,4,20,6,22,8,24,10,26].slice(0,n));
 const start=Math.min(...rr.map(r=>r.a)),end=Math.max(...rr.map(r=>r.b));
 return {start,end,rate(a,b){
   let bytes=0,dt=0;
   for(const r of rr){
     const ms=overlap(a,b,r.a,r.b);
     bytes+=r.bytes*ms/(r.b-r.a);
     dt+=ms;
   }
   assert(dt/(b-a)>n*.97,'reader coverage '+id);
   return bytes/(b-a)/1e6;
 }};
}
const order=['ramtest','cachetest','base','cache','ram','ram','cache','base','cachetest','ramtest'];
const result=[],probes=[];
console.log('meter samples',meter.length,'AC',new Set(meter.map(r=>r.ac)),'minLimit',Math.min(...meter.map(r=>r.limit)),'maxFlag',Math.max(...meter.map(r=>r.flags)),'maxParked',Math.max(...meter.map(r=>r.park)));
for(const [i,mode] of order.entries()){
 const id='run-'+i+'-'+mode;
 const probe=mode.endsWith('test');
 if(partial&&!fs.existsSync(file(id+(probe?'.tsv':'.log'))))break;
 if(probe){
   const p=reader(id,8);
   const b=p.rate(p.start,p.end);
   const q=power(p.start,p.end);
   probes.push({id,gbps:b,...q});
   console.log(id,fmt(b),'GB/s',fmt(q.w),'W',fmt(q.mhz),'MHz');continue;
 }
 const trace=lines(file(id+'.log'));
 const all=trace.join('\n');
 for(const k of ['exit=0','prefetch=3 blocks=0 wait_ms=0','cpu_threads=12 small_batch_cap=8 caller_pinned=true',
   'repacked_isa=avx512vnni cpu_forecast=3','repacked_bytes: 2545867520','gpu_rows: 0'])assert(all.includes(k),id+' '+k);
 const rd=mode==='base'?null:reader(id,2);
 let n=0,prevEnd=0;
 for(const [j,line] of trace.entries()){
   if(!line.startsWith('ROW\t'))continue;
   const row=line.split('\t');
   const ref=reference[n++];
   for(const k of [1,2,3,4,6,7,8,9,10,11,13,14])assert.equal(row[k],ref[k],id+' row '+n+' field '+k);
   assert(trace[j-1].startsWith('AT '));
   const b=+trace[j-1].slice(3);
   const us=+row[5],a=b-us/1000;
   if(prevEnd)assert(Math.abs(a-prevEnd)<60,'stdout may be buffered '+id+' '+(a-prevEnd));
   prevEnd=b;
   if(+row[3]===0)continue;
   const ts=JSON.parse(row[12]),len=ts.length;
   assert.equal(JSON.parse(row[11]).length,len);
   const p=power(a,b);
   result.push({id,mode,trial:+row[3],q:+row[4],ms:us/1000,start:a,end:b,tps:len*1e6/us,decode:(len-1)*1e6/(ts.at(-1)-ts[0]),
    ttft:ts[0]/1000,weightGBs:2.54586752*(+row[9])*1e6/us,readerGBs:rd?rd.rate(a,b):0,jPerToken:p.j/len,...p});
 }
 assert.equal(n,8);
 const sky=result.filter(x=>x.id===id&&x.q===0);
 console.log(id,'sky',sky.map(r=>fmt(r.tps)).join(' / '),'W',fmt(avg(sky.map(r=>r.w))),'MHz',fmt(avg(sky.map(r=>r.mhz))),'GB/s extra',fmt(avg(sky.map(r=>r.readerGBs))));
}
const report={};
for(const q of [0,1]){
 for(const mode of ['base','cache','ram']){
   const rr=result.filter(r=>r.q===q&&r.mode===mode);
   if(!partial)assert.equal(rr.length,6);
   if(!rr.length)continue;
   const key=mode+(q?'-abstract':'-sky');
   const totalMs=rr.reduce((s,r)=>s+r.ms,0);
   const meanW=rr.reduce((s,r)=>s+r.j,0)*1000/totalMs;
   report[key]={count:rr.length,meanW:fmt(meanW),...Object.fromEntries(['tps','decode','ttft','weightGBs','readerGBs','jPerToken','mhz','busy','other','irq'].map(k=>[k,fmt(med(rr.map(r=>r[k])))]))};
   console.log(key,JSON.stringify(report[key]));
 }
}
const quiet={probesGBs:[],sky:[],abstract:[]};
if(fs.existsSync(file('quiet-hashes.csv'))){
 assert.deepEqual(lines(file('quiet-hashes.csv')),lines(file('run-hashes.csv')));
 for(const n of [0,2,4]){
   const p=reader('quiet-'+n+'-ramtest',8);
   quiet.probesGBs.push(fmt(p.rate(p.start,p.end)));
 }
 for(const n of [1,3]){
   const rr=lines(file('quiet-'+n+'-base.log'));
   const on=rr.join('\n');
   for (const k of ['exit=0','prefetch=3 blocks=0 wait_ms=0','cpu_threads=12 small_batch_cap=8 caller_pinned=true',
     'repacked_isa=avx512vnni cpu_forecast=3','repacked_bytes: 2545867520','gpu_rows: 0'])assert(on.includes(k));
   const out=rr.filter(l=>l.startsWith('ROW\t')).map(l=>l.split('\t'));
   assert.equal(out.length,8);
   for(const [j,r] of out.entries()){
     for(const k of [1,2,3,4,6,7,8,9,10,11,13,14])assert.equal(r[k],reference[j][k]);
     if(+r[3])quiet[+r[4]?'abstract':'sky'].push(JSON.parse(r[11]).length*1e6/r[5]);
   }
 }
 quiet.skyMedian=fmt(med(quiet.sky));
 quiet.abstractMedian=fmt(med(quiet.abstract));
 console.log('no telemetry',JSON.stringify(quiet));
}
const sweep={};
if(fs.existsSync(file('sweep-hashes.csv'))){
 for(const [i,n] of [4,8,12,12,8,4].entries()){
   const p=reader('sweep-'+i+'-'+n,n);
   (sweep[n]??=[]).push(fmt(p.rate(p.start,p.end)));
 }
 for(const [n,r] of Object.entries(sweep))console.log('read GB/s',n,r,fmt(avg(r)));
}
if(process.argv.includes('--save')){
 assert(!partial);
 fs.writeFileSync(file('results.json'),JSON.stringify({report,probes,requests:result,quiet,sweep},null,2)+'\n',{flag:'wx'});
}else if(!partial && fs.existsSync(file('results.json'))){
 assert.deepEqual({report,probes,requests:result,quiet,sweep},JSON.parse(fs.readFileSync(file('results.json'),'utf8')));
 console.log('Saved results match all recomputed values.');
}
