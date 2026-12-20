const fs=require('node:fs'),assert=require('node:assert/strict');
const dir=__dirname+'/';
const sum=a=>a.reduce((x,y)=>x+y,0),round=x=>+x.toFixed(4);
const num=(l,k)=>Number(l.match(new RegExp('\\b'+k+'=([.\\d]+)'))[1]);
function read(tag){
 const raw=fs.readFileSync(dir+'35B-'+tag+'.jsonl','utf8').trim().split('\n').map(JSON.parse);
 assert.equal(raw.at(-1).line.code,0);
 const log=raw.map(r=>String(r.line));
 const rows=log.filter(l=>l.startsWith('done='));
 const waves=log.filter(l=>l.startsWith('wave='));
 assert.equal(rows.length,32);assert.equal(waves.length,32);
 const ids=rows.map(l=>JSON.parse(l.split(' tokens=')[1]));
 const results=rows.map((l,i)=>({ids:ids[i],stop:l.match(/stop=(\w+)/)[1]}));
 const inputs=log.filter(l=>l.startsWith('request='));
 const ttft=rows.map(l=>num(l,'ttft'));
 const decoded=sum(waves.map(l=>num(l,'decoded')));
 const generation=sum(waves.map(l=>num(l,'last')-num(l,'first')));
 const tokens=sum(ids.map(v=>v.length)),seconds=sum(rows.map(l=>num(l,'total')));
 const ready=raw.find(r=>String(r.line).startsWith('preload_ready ')).ms/1000;
 const mem=log.filter(l=>l.startsWith('peak_bytes=')).at(-1);
 const policy=log.filter(l=>l.startsWith('preload_policy='));
 return {tag,inputs,results,ttft,decoded,generation,tokens,seconds,ready,policy,peakGiB:round(num(mem,'peak_bytes')/2**30)};
}
const runs=['off0','auto1','auto2','off3','off4','auto5'].map(read);
function metrics(a){
 const total=k=>sum(a.map(v=>v[k]));
 const sorted=a.flatMap(r=>r.ttft).sort((a,b)=>a-b);
 return {full:round(total('tokens')/total('seconds')),decode:round(total('decoded')/total('generation')),ttft:round(sorted[sorted.length/2]),tokens:total('tokens')};
}
const rows=runs.map(r=>{
 assert.deepEqual(r.inputs,runs[0].inputs);
 const changed=r.results.flatMap((v,i)=>JSON.stringify(v)===JSON.stringify(runs[0].results[i])?[]:[i]);
 return {tag:r.tag,ready:round(r.ready),peakGiB:r.peakGiB,policy:r.policy,changed,...metrics([r])};
});
const out={rows,off:metrics([runs[3],runs[4]]),auto:metrics([runs[2],runs[5]])};
fs.writeFileSync(dir+'recheck.json',JSON.stringify(out,null,2)+'\n');
console.table(rows);console.log(out.off,out.auto);
