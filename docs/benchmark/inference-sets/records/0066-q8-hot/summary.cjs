// Pool repetitions by total generated tokens and total time (do not average rates).
const fs=require('node:fs'),{execFileSync}=require('node:child_process'),dir=__dirname+'/';
const groups={short:['b-short-a','k36-short-a','h-short-a','k36-short-b','b-short-b'],
 reply:['k36-reply-a','b-reply-a'],long:['b-long-a','k36-long-a']};
const data={};
for(const [name,ids] of Object.entries(groups)){
 const runs=JSON.parse(execFileSync(process.execPath,[dir+'check.cjs',...ids.map(id=>'q8-'+id)],{encoding:'utf8'}));
 const pooled={};
 for(const mode of new Set(runs.map(r=>r.tag.split('-')[1]))){
    const rows=runs.filter(r=>r.tag.split('-')[1]===mode),sum=k=>rows.reduce((n,r)=>n+r[k],0);
    const round=n=>Number(n.toFixed(4)),mean=k=>round(sum(k)/rows.length);
    pooled[mode]={n:rows.length,decode:round(sum('gen')/sum('dt')),full:round(sum('all')/sum('sec')),wall:mean('wall'),
       loadMs:mean('loadMs'),readWait:mean('wait'),misses:mean('misses'),gpuBusy:mean('gpuBusy'),gpuWait:mean('gpuWait')};
    console.log(name,mode,JSON.stringify(pooled[mode]));
 }
 data[name]={runs,pooled};
}
fs.writeFileSync(dir+'summary.json',JSON.stringify(data,null,2)+'\n');
