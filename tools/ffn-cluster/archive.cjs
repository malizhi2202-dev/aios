const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const dir=path.resolve('output',process.argv[2]||'ffn-cluster');
const set=fs.readFileSync(dir+'/set.txt','utf8').trim();
const name=path.basename(set).slice(0,4);
assert(/^\d{4}$/.test(name));
const dest='docs/benchmark/inference-sets/records/'+name+'-cluster';
const records=fs.readdirSync(dir).filter(f=>/^\d\d-.*\.txt$/.test(f));
assert.equal(records.length,15);
const files=[...records,'coverage.csv','sizes.txt','results.json','report.html','set.txt'];
const h=f=>{
 const fd=fs.openSync(f,'r'),b=Buffer.alloc(1024*1024),sha=crypto.createHash('sha256');
 try {
  for(let n;(n=fs.readSync(fd,b,0,b.length,null))>0;)sha.update(b.subarray(0,n));
  return sha.digest('hex');
 } finally {fs.closeSync(fd)}
};
const inputs=[set,'tools/New-InferenceSet.cjs','output/ffn-study/probe.exe','output/ffn-study/channels.csv','output/ffn-study/norms.bin',...fs.readdirSync(__dirname).filter(f=>/\.(rs|cjs|ps1)$/.test(f)).map(f=>path.join(__dirname,f))];
inputs.push('models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf','output/ffn-study/trace.bin');
for(const f of [...files,'trace.bin','norms.bin','hot.bin','cluster.bin','bench.exe','fit.exe','engine/src/host/mod.rs','engine/src/host/cluster.rs','engine/examples/workload.rs'])inputs.push(dir+'/'+f);
if(fs.existsSync(dir+'/eval.exe'))inputs.push(dir+'/eval.exe');
const md=inputs.map(f=>h(f)+'  '+path.relative(process.cwd(),f).replaceAll('\\','/'));
fs.mkdirSync(dest);
for(const f of files)fs.copyFileSync(dir+'/'+f,dest+'/'+f,fs.constants.COPYFILE_EXCL);
fs.writeFileSync(dest+'/sha256.txt',md.join('\n')+'\n');
console.log(dest);
