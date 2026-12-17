// Retrospective analysis only. Never used for selecting or scoring draft ids.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve('output',process.argv[2]||'hidden-heads');
const get=f=>fs.readFileSync(root+'/'+f,'utf8').trim(),{M,runs}=JSON.parse(get('results.json'));
const bank=fs.readFileSync(root+'/suffix.bin'),phrases=new Set();
for(let i=0;i<bank.length;i+=32){
 const ids=Array.from({length:4},(_,j)=>bank.readUInt32LE(i+j*4));
 if(ids[3]!==0xffffffff)phrases.add(ids.join(','));
}
const data=get('00-base.txt').split(/\r?\n/).filter(x=>x.startsWith('ROW\t1\t')).slice(0,32);
const total=a=>a.reduce((a,b)=>a+b,0);
const overlap=data.map((r,i)=>{
 const ids=JSON.parse(r.split('\t')[12]);
 const count=Math.max(0,ids.length-3);
 let matched=0;
 for(let j=0;j<count;j++)matched+=+phrases.has(ids.slice(j,j+4).join(','));
 return {id:i,matched,count};
});
const result={overlap,matched:total(overlap.map(x=>x.matched)),count:total(overlap.map(x=>x.count)),solo:{},mixed:{}};
for(const kind of ['solo','mixed']){
 const run=k=>runs.filter(r=>r.mode===k).map(r=>r[kind].groups);
 const meanTime=pair=>pair[0].map((v,i)=>(v.elapsed+pair[1][i].elapsed)/2);
 for(const [a,b] of [['span','base'],['span','ngram'],['ngram','base'],['span','near'],['linear','base']]){
  const A=run(a),B=run(b),x=meanTime(A),y=meanTime(B);
  const steps=A[0].map((v,i)=>B[0][i].steps-v.steps);
  const changes=steps.map((saved,i)=>({group:i,saved,us:y[i]-x[i]}));
  const gain=(m,n)=>100*(n/m-1);
  // Resample complete paired batches to keep simultaneous requests together.
  let seed=17713;
  const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
  const gains=[];
  for(let i=0;i<10000;i++){
   let t=0,u=0;
   for(let j=0;j<x.length;j++){
    const k=Math.floor(rand()*x.length);t+=x[k];u+=y[k];
   }
   gains.push(gain(t,u));
  }
  gains.sort((a,b)=>a-b);
  const o={gain:gain(total(x),total(y)),interval:[gains[250],gains[9749]],fewer:steps.filter(v=>v>0).length,more:steps.filter(v=>v<0).length,saved:total(steps),changes};
  assert.equal(o.saved,M[kind][b].steps-M[kind][a].steps);
  result[kind][a+'_'+b]=o;
  console.log(kind,a,b,...[o.gain,...o.interval].map(v=>v.toFixed(2)),o.fewer,o.more,o.saved);
 }
}
console.log('matched 4-grams',result.matched,'/',result.count);
fs.writeFileSync(root+'/diagnostics.json',JSON.stringify(result,null,2)+'\n');
