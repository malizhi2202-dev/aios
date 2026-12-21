// Offline screening only. Historical route counts contain no request order.
const fs=require('node:fs'), assert=require('node:assert/strict');
const input=fs.readFileSync(__dirname+'/../0066-q8-hot/routes.tsv','utf8');
const layers=input.trim().split(/\r?\n/).map(s=>s.trim().split(/\s+/).map(Number).sort((a,b)=>b-a));
const sum=a=>a.reduce((x,y)=>x+y,0);
assert.equal(layers.length,40);
for(const a of layers){
  assert.equal(a.length,256);
  assert(a.every(v=>Number.isSafeInteger(v)&&v>=0));
  assert.equal(sum(a),sum(layers[0]));
}
const hot=42,low=64,high=128,budget=40*96;
const slots=Array(40).fill(low);
const extra=layers.flatMap((a,i)=>a.slice(hot+low,hot+high).map((v,j)=>({v,j,i})));
extra.sort((a,b)=>b.v-a.v||a.j-b.j||a.i-b.i);
for(const {i} of extra.slice(0,budget-40*low))slots[i]++;
assert.equal(sum(slots),budget);
assert(slots.every(x=>x>=low&&x<=high));
const outside=cap=>sum(layers.map((a,i)=>sum(a.slice(hot+cap[i]))));
const before=outside(Array(40).fill(96)),after=outside(slots);
assert(after<=before&&before>0);
console.log(JSON.stringify({sha256:require('node:crypto').createHash('sha256').update(input).digest('hex'),
  slots,budget,hot,observations:40*sum(layers[0]),before,after,reductionPct:100*(before-after)/before,
  screenPass:(before-after)*20>=before},null,2));
