const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const root=path.resolve('output',process.argv[2]||'tensor-branch-v1'),read=f=>fs.readFileSync(f,'utf8').trim();
const set=read(root+'/set.txt'),id=path.basename(set).slice(0,4);
assert(/^\d{4}$/.test(id));
const dest='docs/benchmark/inference-sets/records/'+id+'-tensor-branch';
const {runs,mismatch}=JSON.parse(read(root+'/results.json'));
assert.equal(mismatch.length,0);assert.equal(runs.length,10);
function rows(f){return read(f).split(/\r?\n/).filter(l=>l.startsWith('ROW\t0\t')).map(l=>l.split('\t').filter((_,i)=>[2,3,4,5,6,9,10,12].includes(i)))}
const old='docs/benchmark/inference-sets/records/0007-final-tensor.txt';
const ref=rows(old).slice(0,33);assert.equal(ref.length,33);
const files=[...runs.flatMap(r=>[r.file,r.file.replace('.txt','.csv')]),'control.log','control.err','set.txt','report.html','results.json'];
for(const f of ['host-test.log','no-default-test.log'])if(fs.existsSync(root+'/'+f))files.push(f);
const now=rows(root+'/00-base.txt');
assert.equal(now.length,33);assert.deepEqual(rows(root+'/control.log'),now);
for(const name of ['base','branch','tree']){
 const file=root+'/smoke-'+name+'.log';
 if(!fs.existsSync(file))continue;
 const subset=a=>a.map(r=>r.filter((_,i)=>i!==5&&i!==6));
 assert.deepEqual(subset(rows(file)),subset(ref));
 files.push('smoke-'+name+'.log','smoke-'+name+'.err');
}
const inputs=[set,old,'tools/New-InferenceSet.cjs','models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf','output/engine-next-1216/verified-target/workload.exe',
 ...fs.readdirSync(__dirname).map(f=>path.join(__dirname,f)),...[...files,'bench.exe','engine/Cargo.lock','engine/src/service.rs','engine/src/core.rs',
 'engine/src/forecast.rs','engine/src/host/mod.rs','engine/src/host/graphs.rs','engine/src/host/resident.rs','engine/src/host/resident.ptx',
 'engine/examples/workload.rs'].map(f=>root+'/'+f)];
function sha(f){
 const fd=fs.openSync(f,'r'),buf=Buffer.alloc(1024*1024),h=crypto.createHash('sha256');
 try{for(let n;(n=fs.readSync(fd,buf,0,buf.length,null))>0;)h.update(buf.subarray(0,n));return h.digest('hex')}
 finally{fs.closeSync(fd)}
}
const hashes=inputs.map(f=>sha(f)+'  '+path.relative(process.cwd(),f).replaceAll('\\','/'));
assert(!fs.existsSync(dest));
fs.mkdirSync(dest);
for(const f of files)fs.copyFileSync(root+'/'+f,dest+'/'+f,fs.constants.COPYFILE_EXCL);
fs.writeFileSync(dest+'/sha256.txt',hashes.join('\n')+'\n');
fs.writeFileSync(dest+'/.gitattributes','* -text\n');
fs.writeFileSync(dest+'/.gitignore','!*.log\n');
console.log(dest,files.length,'files',hashes.length,'hashes');
