// Usage: node report.cjs mix   or   node report.cjs q4
const fs=require('node:fs'),{execFileSync}=require('node:child_process'),assert=require('node:assert/strict');
const fmt=process.argv[2],dir=__dirname+'/';
assert.ok(fmt==='mix'||fmt==='q4');
const out={};
for(const [load,mode] of Object.entries({quick:fmt==='mix'?'hv':'ev',short:'h',eight:fmt==='mix'?'h':'e'})){
 const tags=['b',mode].map(m=>'../0065-lab-formats/'+fmt+'-'+m+'-'+load);
 if(fmt==='q4'&&load!=='quick'&&fs.existsSync(dir+fmt+'-b-'+load+'-b.txt'))tags.push(...tags.map(t=>t+'-b'));
 if(load==='quick')tags.unshift('../0062-cpu-transfer/'+fmt+'-b-quick');
 const result=JSON.parse(execFileSync(process.execPath,[dir+'../0063-lab-q8/check.cjs',...tags],{encoding:'utf8'}));
 for(const m of result){
   const log=fs.readFileSync(dir+m.tag+'.txt','utf8');
   const number=key=>Number(log.match(new RegExp('\\b'+key+'=([.\\d]+)'))?.[1]||0);
   m.loadMs=number('load_ms');
   m.gpuInitMs=number('init_ms');
   m.heads=number('heads');
   m.experts=number('experts');
   m.checked=number('checked');
   assert.equal(m.requests,load==='quick'?4:32);
   assert.equal(m.diff.length,0);
   assert.equal(m.gen,15*m.requests);
   console.log(m.tag,m.decode,m.full,m.median,m.p95,m.wall,m.peak,m.checked,m.experts);
 }
 out[load]=result;
}
fs.writeFileSync(dir+fmt+'-results.json',JSON.stringify(out,null,2)+'\n');
