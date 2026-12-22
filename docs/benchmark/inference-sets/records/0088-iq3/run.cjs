const run=require('../../../records/lab-iq3-02/run.cjs');
const assert=require('node:assert/strict');
const set='docs/benchmark/inference-sets/0088-iq3.tsv';
for(const tag of process.argv.slice(2)){
 assert(/^[ab][12]$/.test(tag));
 const gsq=tag.startsWith('b');
 run(__dirname+'/',tag,set,gsq?'7,13,37':null,gsq,false,36,1);
}
