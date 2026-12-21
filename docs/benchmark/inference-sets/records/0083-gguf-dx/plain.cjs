// Sensitivity check after intermittent invalid GPU samples on CPU-only runs.
// Same executable, no nvidia-smi or CPU/memory sampler. Keep every measured row.
const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync}=require('node:child_process');
const d=__dirname+'/',size=process.argv[2],run=process.argv.includes('--run');
assert.ok(['4','06'].includes(size));
const read=f=>fs.readFileSync(d+f,'utf8').trimEnd().split(/\r?\n/);
const save=(f,data)=>fs.writeFileSync(d+f,data,{flag:'wx'});
const cfg=JSON.parse(read(size+'-a1-short.json').join('\n'));
const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
const rows=read('short.ids'),ids=read(size+'-a1-short.txt').map(s=>JSON.parse(s));
const indices=[...Array.from({length:33},(_,i)=>i),33,34,35,36,49,50,57];
const lines=indices.map(i=>rows[i]);
const sum=a=>a.reduce((x,y)=>x+y,0),round=x=>+x.toFixed(5);
const trials={},diffs=[];
for(const key of ['a1','b1','b2','a2']){
 const tag=size+'-plain-'+key,gpu=key.startsWith('b');
 const opts={AIOS_LAB_GGUF_DX12:gpu?'head':'off',AIOS_CPU_TILE_MODE:'matrix',AIOS_LAB_TIMING:'1'};
 if(run){
  const out=fs.openSync(d+tag+'.txt','wx'),err=fs.openSync(d+tag+'.err.txt','wx');
  const start=performance.now();
  const result=spawnSync(cfg.program,cfg.args.map(String),{input:lines.join('\n')+'\n',env:{...env,...opts},stdio:['pipe',out,err],windowsHide:true});
  fs.closeSync(out);fs.closeSync(err);
  save(tag+'.json',JSON.stringify({opts,status:result.status,wall:(performance.now()-start)/1000},null,2)+'\n');
 }
 const meta=JSON.parse(read(tag+'.json').join('\n'));
 assert.deepEqual(meta.opts,opts);assert.equal(meta.status,0);
 const output=read(tag+'.txt').map(s=>JSON.parse(s)),log=read(tag+'.err.txt');
 assert.equal(output.length,indices.length);
 for(const [i,r] of output.entries()){
  if(JSON.stringify(r)!==JSON.stringify(ids[indices[i]]))diffs.push({tag,i,index:indices[i]});
 }
 const stamps=log.filter(l=>/^(first_ns|batch)=/.test(l));
 assert.equal(stamps.length,indices.length);
 const data={2:[],4:[],8:[]},first=[],gaps=[];
 let vectors=0,calls=0;
 for(const [i,line] of stamps.entries()){
  const lengths=lines[i].split('|').map(l=>l.split(' ').length);
  const unique=[...new Set(lengths)];
  calls+=15+unique.length;
  vectors+=15*lengths.length+sum(unique.map(len=>lengths.filter(n=>n>=len).length));
  if(!i)continue;
  if(i<=32){
   const [,ns,a]=line.match(/^first_ns=(\d+) gaps_ns=(\[.*\])$/);
   first.push(+ns);gaps.push(...JSON.parse(a));
  }else{
   const [,w,ns]=line.match(/^batch=(\d+) total_ns=(\d+)$/);
   assert.equal(+w,lengths.length);
   data[w].push(+ns);
  }
 }
 assert.equal(gaps.length,480);
 assert.equal(log.some(l=>l.startsWith('dx6_calls=')),gpu);
 if(gpu)assert.ok(log.some(l=>l.startsWith('dx6_calls='+calls+' vectors='+vectors+' checked_logits=0 ')));
 const g=[...gaps].sort((a,b)=>a-b);
 const times={decode:sum(gaps),full:sum(first)+sum(gaps),w2:sum(data[2]),w4:sum(data[4]),w8:sum(data[8])};
 trials[key]={times,firstMs:round(sum(first)/32e6),p50:g[239]/1e6,p95:g[455]/1e6,max:g[479]/1e6,load:parseInt(log.find(l=>l.startsWith('load_ns=')).split('=')[1])/1e9,wall:meta.wall};
}
const n={decode:480,full:512,w2:128,w4:128,w8:128};
const grouped={};
for(const suffix of ['1','2','']){
 const select=a=>(suffix?[a+suffix]:[a+'1',a+'2']).map(t=>trials[t]);
 const speed=(a,k)=>n[k]*1e9*select(a).length/sum(select(a).map(t=>t.times[k]));
 const group={};
 for(const k of Object.keys(n)){
   const cpu=speed('a',k),dx=speed('b',k);
   group[k]={cpu:round(cpu),dx:round(dx),pct:round(100*(dx/cpu-1))};
 }
 grouped[suffix||'combined']=group;
}
console.log(JSON.stringify({size,trials,grouped,diffs},null,2));
if(diffs.length)process.exitCode=1;
