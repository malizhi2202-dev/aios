const fs=require('node:fs'),assert=require('node:assert/strict'),{execFileSync}=require('node:child_process'),dir=__dirname+'/';
const read=p=>fs.readFileSync(dir+p,'utf8').trim();
const groups={two:["q8-k42s96-two-a","q8-k42fs96-two-a","q8-k42fs96-two-b","q8-k42s96-two-b"],eight:["q8-k42fs96-eight-a","q8-k42s96-eight-a","q8-k42s96-eight-b","q8-k42fs96-eight-b"],"quick":["q8-bs96-quick-a","q8-v42fs96-quick-a"],"long":["q8-k42s96-long-a","q8-k42fs96-long-a","q8-k42fs96-long-b","q8-k42s96-long-b"],"four":["q8-k42fs96-four-a","q8-k42s96-four-a","q8-k42s96-four-b","q8-k42fs96-four-b"],"short":["q8-k42s96-short-a","q8-k42fs96-short-a","q8-k42fs96-short-b","q8-k42s96-short-b"]};
const trace=t=>read(t+'.txt').split(/\r?\n/).filter(l=>/^(request|done)=/.test(l)).map(l=>l.replace(/ ttft=[^ ]+ total=[^ ]+ tokens=/,' tokens='));
const round=n=>+n.toFixed(4);
const selected=process.argv.slice(2);
const all={};
for(const name of selected.length?selected:Object.keys(groups)){
 const tags=groups[name];
 const runs=JSON.parse(execFileSync(process.execPath,[dir+'check.cjs',...tags],{encoding:'utf8'}));
 if(name==='long')assert.deepEqual(trace(tags[0]),trace('../0066-q8-hot/q8-bs96-long-r3a'));
 if(name==='short')for(const tag of tags)assert.deepEqual(trace(tag).slice(0,8),trace(groups.quick[0]));
 for(const r of runs){
  const samples=read(r.tag+'.csv').split(/\r?\n/).map(l=>l.split(',').slice(1).map(Number)).filter(x=>x.length===4&&x.every(Number.isFinite));
  r.board=samples.length?{n:samples.length,peakMiB:Math.max(...samples.map(x=>x[1])),avgPercent:round(samples.reduce((s,x)=>s+x[0],0)/samples.length)}:null;
  r.cores=round(r.cpu/r.wall);
 }
 const combined={};
 for(const flag of new Set(runs.map(r=>r.tag.split('-')[1]))){
   const a=runs.filter(r=>r.tag.split('-')[1]===flag);
   const sum=k=>a.reduce((s,r)=>s+r[k],0);
   const mean=k=>round(sum(k)/a.length);
   const group={k:a.map(r=>r.k),rates:a.map(r=>r.decode),decode:round(sum('gen')/sum('dt')),full:round(sum('all')/sum('sec')),
      moe:mean('moe'),cold:mean('coldJobs'),coldCompute:mean('coldCompute'),coldJoin:mean('coldJoin'),wall:mean('wall'),load:mean('loadMs'),wait:mean('wait'),misses:mean('misses'),gpuWait:mean('gpuWait'),gpuBusy:mean('gpuBusy'),
      share:round(100*sum('gpuVectors')/sum('routed')),peak:Math.max(...a.map(r=>r.peak)),
      vram:Math.max(...a.map(r=>r.board?.peakMiB??0)),cores:mean('cores')};
   combined[flag]=group;
   console.log(name,flag,JSON.stringify(group));
 }
 all[name]={runs,combined};
}
if(!selected.length)fs.writeFileSync(dir+'summary.json',JSON.stringify(all,null,2)+'\n');
