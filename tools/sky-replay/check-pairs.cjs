const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve('output',process.argv[2]||'sky-replay');
const read=f=>fs.readFileSync(root+'/'+f,'utf8').trim().split(/\r?\n/);
const median=a=>{const x=[...a].sort((a,b)=>a-b);return (x[(x.length-1)>>1]+x[x.length>>1])/2};
const raw=read('00-paired.log');
for(const s of ['exit=0','cpu_threads=12 small_batch_cap=8 caller_pinned=true','repacked_isa=avx512vnni cpu_forecast=3','repacked_bytes: 2545867520','gpu_rows: 0'])assert(raw.some(l=>l.includes(s)),s);
const ref=['01-base.log','02-adaptive.log'].map(f=>read(f));
const shape=l=>l.split('\t').filter((_,i)=>![3,5,12].includes(i));
const counters=l=>l.split('\t').filter((_,i)=>![1,9,10].includes(i));
const trials=[[],[]];
let arm,round,prompt,count=0;
for(const l of raw){
 if(l.startsWith('ARM\t')){
  [,round,prompt,arm]=l.split('\t').map(Number);
  assert.equal(round,Math.floor(count/4));assert.equal(prompt,Math.floor(count/2)%2);
  assert.equal(arm,(round+count)%2);count++;
 }else if(l.startsWith('TRACE\t')){
  assert.deepEqual(counters(l),counters(ref[arm].find(s=>s.startsWith('TRACE\t'+Math.min(round,1)+'\t'+prompt+'\t'))));
 }else if(l.startsWith('ROW\t')){
  const f=l.split('\t');
  assert.equal(+f[3],round);assert.equal(+f[4],prompt);
  const origin=ref[arm].find(s=>s.startsWith('ROW\tcpu\t1\t'+Math.min(round,1)+'\t'+prompt+'\t'));
  assert.deepEqual(shape(l),shape(origin));
  const t=JSON.parse(f[12]),n=JSON.parse(f[11]).length;
  assert.equal(n,t.length);assert(+f[5]>=t.at(-1)&&t[0]>0);
  trials[prompt][round]??={round,first:round%2?'adaptive':'base'};
  trials[prompt][round][arm?'adaptive':'base']={us:+f[5],tps:n*1e6/f[5],dps:(n-1)*1e6/(t.at(-1)-t[0]),firstMs:t[0]/1000};
 }
}
assert.equal(count,28);
const result={};
for(const [q,key] of ['sky','abstract'].entries()){
 const a=trials[q].slice(1);assert.equal(a.length,6);
 for(const v of a)v.gain=100*(v.base.us/v.adaptive.us-1);
 const v=result[key]={};
 for(const arm of ['base','adaptive']){
  v[arm]=Object.fromEntries(['tps','dps','firstMs'].map(k=>[k,median(a.map(r=>r[arm][k]))]));
 }
 v.gain=100*(v.adaptive.tps/v.base.tps-1);v.faster=a.filter(r=>r.gain>0).length;
 v.medianPairedGain=median(a.map(r=>r.gain));
 v.totalGain=100*(a.reduce((s,r)=>s+r.base.us,0)/a.reduce((s,r)=>s+r.adaptive.us,0)-1);
 console.log(key,v,a.map(r=>r.gain.toFixed(2)));
 v.rows=trials[q];
}
fs.writeFileSync(root+'/pairs.json',JSON.stringify(result,null,2)+'\n');
