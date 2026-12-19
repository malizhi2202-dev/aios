const fs=require('node:fs'),assert=require('node:assert/strict');
const load=name=>fs.readFileSync(__dirname+'/'+name+'.txt','utf8');
const parse=s=>Object.fromEntries([...s.matchAll(/(\w+)=([^ ]+)/g)].map(([,k,x])=>[k,isNaN(+x)?x:+x]));
const raw=load('precision-control');
assert.match(raw,/test result: ok\. 1 passed/);
const inputs=name=>load(name).split(/\r?\n/).filter(s=>s.startsWith('sample=')).map(parse);
const before=inputs('channels'),after=inputs('precision-control');
const report=raw.split(/\r?\n/).filter(s=>s.startsWith('method=')).map(parse);
assert.equal(report.length,6);
assert.equal(after.length,320*6);
for(const name of ['base','mix384','mix256']){
 const get=rows=>rows.filter(s=>s.method===name);
 assert.equal(get(after).length,320);
 assert.deepEqual(get(after),get(before));
}
const comparisons=[];
for(const width of [384,256]){
 const a=after.filter(s=>s.method==='mix'+width),b=after.filter(s=>s.method==='random'+width);
 assert.equal(a.length,b.length);
 let better=0;
 a.forEach((s,i)=>{
   for(const field of ['sample','layer','expert','prompt','pos'])assert.equal(s[field],b[i][field]);
   if(s.relative<b[i].relative)better++;
 });
 const l2=key=>report.find(r=>r.method===key+width).relative_l2;
 comparisons.push({width,better,samples:a.length,l2_reduction_pct:100*(1-l2('mix')/l2('random'))});
}
console.log(JSON.stringify({report,comparisons},null,2));
