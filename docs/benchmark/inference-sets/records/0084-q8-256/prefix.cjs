// Verify identical inputs and common output prefixes after the cap change.
const fs=require('node:fs'),assert=require('node:assert/strict');
const d=__dirname+'/',short=d+'../0084-q8-overlap/';
const read=f=>fs.readFileSync(f,'utf8').trimEnd().split(/\r?\n/);
const base=read(short+'mixed.tsv').slice(1);
const test=read(d+'mixed.tsv').slice(1);
assert.equal(base.length,32);
assert.deepEqual(base.map(l=>l.replace('\t64\tlong\t','\t256\tlong\t')),test);
function load(root,tag){
 const rows=read(root+'q8-k42s96-mixed-'+tag+'.txt');
 const ids=rows.filter(l=>l.startsWith('request=')).map(l=>l.replace('limit=256 ','limit=64 '));
 const results=rows.filter(l=>l.startsWith('done=')).map(l=>({stop:l.match(/stop=(\w+)/)[1],out:JSON.parse(l.split(' tokens=')[1])}));
 assert.equal(ids.length,32);assert.equal(results.length,32);
 return {ids,results};
}
for(const tag of ['cold1','base1','base2','cold2'].slice(0,Number(process.argv[2]||4))){
 const a=load(short,tag),b=load(d,tag);
 assert.deepEqual(a.ids,b.ids);
 let checked=0;
 for(const [i,r] of a.results.entries()){
  const v=b.results[i];
  if(r.stop==='eos'||test[i].split('\t')[3]==='16')assert.deepEqual(r,v);
  assert.deepEqual(v.out.slice(0,r.out.length),r.out);
  checked+=r.out.length;
 }
 console.log(tag,checked,'common tokens matched');
}
