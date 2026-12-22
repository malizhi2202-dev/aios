// Run from repository root. Recompute on retained sets, no model execution.
const fs=require('node:fs'),assert=require('node:assert/strict'),{execFileSync}=require('node:child_process');
const tags=process.argv.slice(2);
const rows=JSON.parse(execFileSync(process.execPath,[__dirname+'/check.cjs',...tags],{encoding:'utf8'}));
const sum=xs=>xs.reduce((a,b)=>a+b,0);
const group={};
const raw=k=>fs.readFileSync(__dirname+'/'+k+'.txt','utf8').split(/\r?\n/);
for(const tag of tags){
 const key=tag.replace(/\d+$/,'');
 const logs=raw(tag),r=rows[tag],s=group[key]??=[];
 const strip=ls=>ls.filter(l=>l.startsWith('done=')).map(l=>l.match(/stop=(\w+)/)[1]+' '+l.split(' tokens=')[1]);
 if(s.length)assert.deepEqual(strip(logs),strip(raw(s[0].tag)));
 const metrics=Object.fromEntries(logs.filter(l=>/^(dense_calls|global_steps|hot_batches|hot_dispatches)=/.test(l))
  .flatMap(l=>l.split(' ').map(kv=>kv.split('=')).map(([k,v])=>[k,Number(v)]).filter(([k,v])=>Number.isFinite(v))));
 s.push({tag,...r,metrics});
}
let base;
for(const [name,s] of Object.entries(group)){
 const total=k=>sum(s.map(k));
 const gen=total(x=>x.gen),time=total(x=>x.sec),tps=gen/time;
 base??=tps;
 const avg=k=>total(x=>x[k])/s.length;
 console.log(name,s.map(x=>x.tps).join('/'),tps.toFixed(3),((tps/base-1)*100).toFixed(2)+'%',
 'first',avg('medianFirstMs').toFixed(1),'gap',avg('p95StepMs').toFixed(1),
 'e2e',((gen+s.length*raw(s[0].tag).filter(l=>l.startsWith('done=')).length)/total(x=>sum(raw(x.tag).filter(l=>l.startsWith('wave=')).map(l=>+l.match(/last=([.\d]+)/)[1])))).toFixed(3),
 'hotMs',s.map(x=>x.phase.gen_hot),'moeMs',s.map(x=>x.phase.gen_moe),
 'mem',Math.max(...s.map(x=>x.gpuMiB)),'diff',s[0].diff.join(','));
}
