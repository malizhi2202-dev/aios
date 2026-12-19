// Parse raw Rust diagnostics. Keep all six permutations, including the first.
const fs=require('node:fs');
const assert=require('node:assert/strict');
const raw=fs.readFileSync(__dirname+'/profile.txt','utf8');
assert.match(raw,/test result: ok\. 1 passed/);
const last=raw.split(/\r?\n/).find(s=>s.startsWith('cumulative_layer=39 '));
const counts=Object.fromEntries([...last.matchAll(/(gate|up|down)=Counts \{ ([^}]+) \}/g)].map(([,k,s])=>[k,parse(s)]));
function parse(s) {
  return Object.fromEntries([...s.matchAll(/(\w+)(?:=|: )([\d.]+)/g)].map(([,k,v])=>[k,Number(v)]));
}
const parts=Object.values(counts);
assert.equal(parts.length,3);
const total=Object.fromEntries(Object.keys(parts[0]).map(k=>[k,parts.reduce((a,b)=>a+b[k],0)]));
assert.equal(total.elements,40*256*3*2048*512);
const other=parse(raw.match(/^non_routed_files=.*$/m)[0]);
const sample=parse(raw.match(/^samples=.*$/m)[0]);
assert.equal(sample.samples,160);
const variants={};
for(const [,kind,n,l2,worst] of raw.matchAll(/^(width|active)=(\d+) relative_l2=([\d.]+) worst=([\d.]+)/gm)){
  const key=(kind==='active'?'dynamic':'static')+n;
  variants[key]={l2:+l2,worst:+worst};
}
variants.static512={l2:0,worst:0};
for(const [,round,path,n,count,us] of raw.matchAll(/^round=(\d+) path=(\w+) width=(\d+) count=(\d+) us=(\d+)/gm)){
  assert.equal(+count,160);
  const entry=variants[path+n];
  (entry.rounds??=[])[+round]=us/count;
}
const median=values=>{
  const a=values.slice().sort((a,b)=>a-b);
  assert.equal(a.filter(Number.isFinite).length,6);
  return (a[2]+a[3])/2;
};
for(const [key,entry] of Object.entries(variants)){
  entry.median_us=median(entry.rounds);
  entry.speed=median(variants.static512.rounds)/entry.median_us;
  entry.weight_bytes=key.startsWith('dynamic')?1024*2176+512*2048+16*2048*4:3*Number(key.slice(6))*2176;
}
assert.equal(Object.keys(variants).length,6);
const pct=(n,d)=>100*n/d;
console.log(JSON.stringify({counts,total,other,sample,
  routed_zero_pct:pct(total.zeros,total.elements),other_zero_pct:pct(other.zeros,other.elements),
  all_zero_pct:pct(total.zeros+other.zeros,total.elements+other.elements),
  sample_bf_zero_pct:pct(sample.bf_zero,sample.elements),
  sample_q_zero_pct:pct(sample.q_zero,sample.elements),
  size_increase_pct:pct(sample.mask_bytes-sample.bytes,sample.bytes),variants},
  (_,v)=>typeof v==='number'?+v.toFixed(8):v,2));
