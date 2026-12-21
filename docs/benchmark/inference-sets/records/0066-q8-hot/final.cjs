const fs=require('node:fs'),assert=require('node:assert/strict'),{execFileSync}=require('node:child_process');
const dir=__dirname+'/';
const data={};
for(const [name,tags] of Object.entries({
 short:['bs96-short-r2a','k42s96-short-r3a','bs96-short-r3a'],
 long:['bs96-long-r2a','bs96-long-r3a','bs96-long-r3t10a','k42s96-long-r3a','k42s96-long-r3t6a',
        'k42s96-long-r3t10a','k42s96-long-r3t10b','k42s96-long-r3t12a','k42s96-long-r3t16a']
})){
 const rows=JSON.parse(execFileSync(process.execPath,[dir+'check.cjs',...tags.map(t=>'q8-'+t)],{encoding:'utf8'}));
 for(const row of rows){
   assert.equal(row.all,name==='short'?512:256);
   assert.deepEqual(row.diff,[]);
   const cfg=JSON.parse(fs.readFileSync(dir+row.tag+'.txt','utf8').split('\n')[0]).opts;
   assert.equal(+cfg.AIOS_Q4_THREADS,+(row.tag.match(/r3t(\d+)/)?.[1]||8));
   assert.ok(cfg.AIOS_QWEN4_EXE.includes(row.tag.includes('r3')?'35-lab-hot3/':'35-lab-hot2/'));
   console.log(row.tag,row.decode,row.full,row.wall,row.wait,row.peak,row.diff);
 }
 data[name]=rows;
}
const pair=data.long.filter(r=>r.tag.includes('k42s96-long-r3t10'));
assert.equal(pair.length,2);
data.t10=Number((510/(pair[0].dt+pair[1].dt)).toFixed(4));
console.log('10 threads hybrid pooled',data.t10);
fs.writeFileSync(dir+'final.json',JSON.stringify(data,null,2)+'\n');
