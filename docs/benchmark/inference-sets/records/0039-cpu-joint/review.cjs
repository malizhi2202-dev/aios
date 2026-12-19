const {read,compare}=require('./analyze.cjs');
const assert=require('node:assert/strict');
const cases=require('../0037-cpu-waves/set.cjs');
const arg=process.argv[2];
if(arg==='qa'){
 const [q8,base,joint]=['q8','base','joint'].map(k=>read('qa-'+k,8,'../../0037-wave37.tsv'));
 const scores=[q8,base,joint].map(run=>{
   const failed=[],good=[];
   for(const {id,text,prompt} of run.rows){
     const [,q,expected]=cases[id];assert.equal(q,prompt);
     if(!expected)continue;
     const value=text.replace(/<\|(?:im_end|endoftext)\|>$/,'').trim();
     if(expected===value)good.push(id);else failed.push({id,expected,value});
   }
   assert.equal(good.length+failed.length,24);
   return {name:run.perf.name,score:good.length,failed,good};
 });
 console.log(JSON.stringify({scores,diffMix:compare(base,joint),diffQ8:compare(q8,joint),q8,base,joint},null,2));
}else{
 const data=[];
 for(const w of [1,2,4,8]){
   let a=read('base',w),b=read('joint',w),c=read('repeat-base',w),d=read('repeat-joint',w);
   const combine=(x,y)=>{
     const u=x.perf,v=y.perf;
     const f=r=>r.waves.flatMap(k=>k.times.slice(1).filter(t=>t[1]===w));
     const full=f(x).concat(f(y));
     const sum=fn=>full.reduce((n,t)=>n+fn(t),0);
     return {first:u.tps,repeat:v.tps,tps:(u.decoded+v.decoded)/(u.sec+v.sec),avgLane:(u.avgLane+v.avgLane)/2,peak:Math.max(u.peak,v.peak),full:1000*sum(t=>t[1]+(t[3]||0))/sum(t=>t[0]),rounds:full.length,
       e2e:(u.decoded+v.decoded+16)/((u.decoded+8)/u.e2e+(v.decoded+8)/v.e2e),
       ttft:[u.ttft,v.ttft]};
   };
   const control=combine(a,c),candidate=combine(b,d);
   data.push({w,control,candidate,ratio:candidate.tps/control.tps,diffs:[compare(a,b),compare(a,c),compare(a,d)],reverse:[c.perf,d.perf]});
 }
 console.log(JSON.stringify(data,null,2));
}
