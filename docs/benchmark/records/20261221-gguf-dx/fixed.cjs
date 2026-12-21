const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync}=require('node:child_process');
const d=__dirname+'/',exe='output/aios-lab/release/aios-lab.exe';
const [size,check]=process.argv.slice(2);
assert(['4','06'].includes(size));
const read=f=>fs.readFileSync(f,'utf8').trimEnd().split(/\r?\n/);
const rows=read('docs/benchmark/inference-sets/records/0054-gguf-resident/ids.tsv');
const gold=read(d+'../20261221-general-lab/final/'+size+'.txt').map(l=>JSON.parse(l).ids);
const model=size==='4'?'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf':'models/Qwen3-0.6B-Q4_K_M.gguf';
const batch=[2,4,8].map(n=>rows.slice(0,n).join('|'));
const input=[...rows,...batch].join('\n')+'\n';
const dest=d+size+'-verify';
const opts={AIOS_CPU_TILE_MODE:'matrix',AIOS_LAB_GGUF_DX12:'verify',AIOS_LAB_TIMING:'1'};
const args=['generate',model,'16','8'];
if(!check){
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 fs.writeFileSync(dest+'.json',JSON.stringify({exe,args,opts},null,2),{flag:'wx'});
 const out=fs.openSync(dest+'.txt','wx'),err=fs.openSync(dest+'.err.txt','wx');
 const r=spawnSync(exe,args,{input,env:{...env,...opts},stdio:['pipe',out,err]});
 fs.closeSync(out);fs.closeSync(err);assert.equal(r.status,0);
}
assert.deepEqual(JSON.parse(fs.readFileSync(dest+'.json')),{exe,args,opts});
const results=read(dest+'.txt').map(s=>JSON.parse(s)),log=read(dest+'.err.txt').join('\n');
assert.equal(results.length,35);
for(const [i,r] of results.entries()){
 assert.equal(r.stop,'limit');
 if(i<32){assert.equal(r.input,rows[i].split(' ').length);assert.deepEqual(r.ids,gold[i]);}
 else {const n=[2,4,8][i-32];assert.equal(r.batch,n);assert.deepEqual(r.ids,gold.slice(0,n));}
}
const [,calls,vectors,checked]=log.match(/dx6_calls=(\d+) vectors=(\d+) checked_logits=(\d+)/).map(Number);
assert.match(log,/dx6_ready rows=151936 .* verify=true/);
assert.ok(vectors>=46*16 && calls>=512);assert.equal(checked,151936*vectors);
console.log({size,calls,vectors,checked,matching:46,tokens:46*16});
