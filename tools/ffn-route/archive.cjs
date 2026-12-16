const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const root=path.resolve('output',process.argv[2]||'ffn-route');
const set=fs.readFileSync(root+'/set.txt','utf8').trim(),id=path.basename(set).slice(0,4);
assert(/^\d{4}$/.test(id));
const dest='docs/benchmark/inference-sets/records/'+id+'-route';
const {runs,controlMatches}=JSON.parse(fs.readFileSync(root+'/results.json','utf8'));
assert.equal(controlMatches,33);assert.equal(runs.length,9);assert.equal(runs[8].exec.positions,runs[8].exec.verified);
const records=[...runs.map(r=>r.file),'control.txt','control.err','set.txt','report.html','results.json','plan.bin'];
const inputs=[set,'tools/New-InferenceSet.cjs','models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf','output/ffn-study/control.exe',
 'output/ffn-study/base.log','output/ffn-cluster/cluster.bin',...fs.readdirSync(__dirname).map(f=>path.join(__dirname,f))];
for(const file of [...records,'bench.exe','bench-src/src/host/mod.rs','bench-src/src/host/cpu.rs','bench-src/src/host/transposed.rs',
 'bench-src/src/host/route.rs','bench-src/src/host/route_kernel.rs','bench-src/examples/workload.rs','bench-src/src/kernel.rs',
 'bench-src/src/core.rs','bench-src/src/service.rs','bench-src/Cargo.lock'])inputs.push(root+'/'+file);
for(const f of ['smoke.txt','smoke.err','cal.txt','cal.err','cal.bin','cal.exe','cal-src/src/host/mod.rs']){
 if(!fs.existsSync(root+'/'+f))continue;
 inputs.push(root+'/'+f);
 if(/\.(txt|err)$/.test(f))records.push(f);
}
function sha(file){
 const fd=fs.openSync(file,'r'),buf=Buffer.alloc(1024*1024),h=crypto.createHash('sha256');
 try{for(let n;(n=fs.readSync(fd,buf,0,buf.length,null))>0;)h.update(buf.subarray(0,n));return h.digest('hex')}
 finally{fs.closeSync(fd)}
}
const hashes=inputs.map(f=>sha(f)+'  '+path.relative(process.cwd(),f).replaceAll('\\','/'));
fs.mkdirSync(dest);
for(const f of records)fs.copyFileSync(root+'/'+f,dest+'/'+f,fs.constants.COPYFILE_EXCL);
fs.writeFileSync(dest+'/sha256.txt',hashes.join('\n')+'\n');
console.log(dest,records.length,'files',hashes.length,'hashes');
