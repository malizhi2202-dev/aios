const fs=require('node:fs'),assert=require('node:assert/strict');
const dir=__dirname+'/';
const logs=name=>fs.readFileSync(dir+name+'.jsonl','utf8').trim().split('\n').map(s=>JSON.parse(s));
const sum=v=>v.reduce((a,b)=>a+b,0), median=v=>[...v].sort((a,b)=>a-b)[Math.floor(v.length/2)];
const round=x=>+x.toFixed(3);
const rate=v=>round(sum(v.map(x=>x.ids.length))/sum(v.map(x=>x.t)));
function parse(name,big){
 const log=logs(name), rows=log.filter(r=>typeof r.line==='string');
 const last=log.at(-1).line;
 assert.equal(last.code,0,name);
 const ready=rows.filter(r=>/^(ready |preload_ready )/.test(r.line));
 assert.equal(ready.length,1,name);
 const res=rows.filter(r=>/^(result |done=)/.test(r.line));
 const modes=rows.filter(r=>r.line.startsWith('preload_')).map(r=>r.line);
 const groups={};
 for(const {line} of res){
   const list=JSON.parse(line.split(big?' tokens=':' ids=')[1]);
   const ids=big?list:list.flat();
   const width=big?1:list.length;
   const t=Number(line.match(/(?:seconds|total)=([\d.]+)/)[1]);
   const ttft=big?Number(line.match(/ttft=([\d.]+)/)[1]):null;
   const stop=big?line.match(/stop=(\w+)/)[1]:null;
   if(big)assert.equal(+line.match(/^done=(\d+)/)[1],groups[1]?.length||0);
   (groups[width]??=[]).push({ids,t,ttft,stop,list});
 }
 return {groups,modes,start:round(ready[0].ms/1000),wall:round(log.at(-1).ms/1000),minFree:round(Math.min(...log.map(x=>x.free))/2**30)};
}
function compare(base,cur){
 const flat=v=>v.flatMap(x=>x.stop?[{ids:x.ids,stop:x.stop}]:x.list.map(ids=>({ids})));
 const a=flat(base),b=flat(cur);assert.equal(a.length,b.length);
 const diff=a.flatMap((v,i)=>JSON.stringify(v)===JSON.stringify(b[i])?[]:[i]);
 return {requests:a.length,tokens:sum(b.map(x=>x.ids.length)),diff};
}
function report(size){
 const big=size==='35B', keys=['off0','auto1','auto2','off3'];
 const runs=keys.map(k=>parse(size+'-'+k,big));
 const out={startup:runs.map(x=>x.start),wall:runs.map(x=>x.wall),minFree:runs.map(x=>x.minFree),policy:runs.map(x=>x.modes)};
 for(const w of big?[1]:[1,2,4,8]){
   const v=runs.map(r=>r.groups[w]);
   assert.ok(v.every(r=>r.length===32/w));
   const off=v[0].concat(v[3]),auto=v[1].concat(v[2]);
   out[w]={rates:v.map(rate),off:rate(off),auto:rate(auto),pct:round(100*(rate(auto)/rate(off)-1)),pairs:[compare(v[0],v[1]),compare(v[3],v[2])],replayOff:compare(v[0],v[3]),replayAuto:compare(v[1],v[2])};
   if(big)out[w].ttft=[off,auto].map(rows=>median(rows.map(x=>x.ttft)));
 }
 return out;
}
function stress(){
 const rs=['off','auto'].map(k=>{
  const log=logs('pressure-'+k);assert.equal(log.at(-1).line.n,64);
  const send=log.filter(r=>r.line.send!==undefined);
  const results=log.filter(r=>String(r.line).startsWith('result ')).map((r,i)=>{
   const list=JSON.parse(r.line.split(' ids=')[1]);return {list,ids:list.flat(),t:(r.ms-send[i].ms)/1000};
  });
  const phases=[[0,8],[8,16],[16,24],[24,64]].map(([a,b])=>rate(results.slice(a,b)));
  return {results,phases,minFree:Math.min(...log.map(r=>r.freeMiB)),events:log.filter(r=>String(r.line).startsWith('preload_')).map(r=>[send.filter(s=>s.ms<=r.ms).length,r.line])};
 });
 return {modes:rs.map(({results,...r})=>r),match:compare(rs[0].results,rs[1].results)};
}
for(const s of process.argv.slice(2)){
 const data=s==='pressure'?stress():report(s);
 fs.writeFileSync(dir+s+'-summary.json',JSON.stringify(data,null,2)+'\n');
 console.log(s,data);
}
