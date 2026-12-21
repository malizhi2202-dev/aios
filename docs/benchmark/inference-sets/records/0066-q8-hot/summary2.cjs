// Pool repetitions by total generated tokens and total time (do not average rates).
const fs=require('node:fs'),{execFileSync}=require('node:child_process'),dir=__dirname+'/';
const groups={short:['bs96-short-r2a','k42s96-short-r2a','k42s96-short-r2b','bs96-short-r2b'],
 long:['bs96-long-r2a','k42s96-long-r2a','k42ps96-long-r2a','k42-long-r2a','k42s96-long-r2b','bs96-long-r2b'],
 verify:['bs96-quick-r2','v42s96-quick-r2b']};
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
fs.writeFileSync(dir+'summary2.json',JSON.stringify(data,null,2)+'\n');
