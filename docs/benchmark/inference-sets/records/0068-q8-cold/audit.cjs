// Check cross-width behaviour and preserve per-wave comparisons for both rounds.
const fs=require('node:fs'),assert=require('node:assert/strict'),dir=__dirname+'/';
const read=f=>fs.readFileSync(dir+f,'utf8').trim();
const n=(s,key)=>Number(s.match(new RegExp('\\b'+key+'=([.0-9]+)'))[1]);
const round=v=>+v.toFixed(4);
const data=JSON.parse(read('summary.json')),audit={};
const meta=read('short.tsv').split(/\r?\n/).slice(1).map(l=>l.split('\t'));
let shortTrace;
for(const name of ['short','two','four','eight','long']){
 const runs=data[name].runs, dataByTag={};
 for(const r of runs){
   const lines=read(r.tag+'.txt').split(/\r?\n/);
   const trace=lines.filter(l=>/^(request|done)=/.test(l)).map(l=>l.replace(/ ttft=[^ ]+ total=[^ ]+ tokens=/,' tokens='));
   // Logs interleave multiple requests before their completions. Compare
   // both ordered sequences independently without throwing away IDs.
   const byType=[trace.filter(l=>l.startsWith('request=')),trace.filter(l=>l.startsWith('done='))];
   if(name==='short')shortTrace=byType;
   if(['two','four','eight'].includes(name))assert.deepEqual(byType,shortTrace);
   const waves=lines.filter(l=>l.startsWith('wave='));
   if(r.coldJobs){assert.equal(r.coldJobs,r.misses);assert.ok(r.coldRows<=r.routed-r.gpuVectors);}
   dataByTag[r.tag]=waves.map((w,i)=>{
     const width=n(w,'lanes'),first=n(w,'first'),sec=n(w,'last');
     return {i,width,decoded:n(w,'decoded'),first,sec,dt:sec-first,
       scene:name==='long'?['0050']:meta.slice(i*width,i*width+width).map(m=>m[5]),
       inputStyle:name==='long'?['long']:meta.slice(i*width,i*width+width).map(m=>m[4])};
   });
 }
 const pairs=[];
 for(const suffix of ['a','b']){
   const ctrl=runs.find(r=>r.tag.endsWith('-'+suffix)&&!r.coldJobs);
   const next=runs.find(r=>r.tag.endsWith('-'+suffix)&&r.coldJobs);
   for(const key of ['misses','routed','gpuVectors','accepted','attempted','gen'])assert.equal(ctrl[key],next[key]);
   const a=dataByTag[ctrl.tag],b=dataByTag[next.tag];
   for(let i=0;i<a.length;i++){
      assert.equal(a[i].decoded,b[i].decoded);
      pairs.push({suffix,i,scene:a[i].scene,inputStyle:a[i].inputStyle,
        decoded:a[i].decoded,controlDt:a[i].dt,fusedDt:b[i].dt,controlFirst:a[i].first,fusedFirst:b[i].first});
   }
 }
 function stats(rows){
   if(!rows.length)return null;
   const sum=k=>rows.reduce((s,r)=>s+r[k],0);
   return {waves:rows.length,faster:rows.filter(r=>r.fusedDt<r.controlDt).length,
     decode:['controlDt','fusedDt'].map(k=>round(sum('decoded')/sum(k))),
     first:['controlFirst','fusedFirst'].map(k=>round(sum(k)/rows.length))};
 }
 audit[name]={all:stats(pairs),firstWave:stats(pairs.filter(p=>!p.i)),later:stats(pairs.filter(p=>p.i)),pairs};
 if(name==='short')audit.short.byStyle=Object.fromEntries(['brief','medium','short','long'].map(key=>[key,stats(pairs.filter(p=>p.inputStyle[0]===key))]));
 console.log(name,JSON.stringify(audit[name].all));
}
fs.writeFileSync(dir+'audit.json',JSON.stringify(audit,null,2)+'\n');
