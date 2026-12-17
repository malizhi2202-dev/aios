const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto'),cp=require('node:child_process');
const run=process.argv[2]||'sky-replay',root=path.resolve('output',run);
const dest='docs/benchmark/records/sky-replay-20261217';
assert(!fs.existsSync(dest));
for(const f of ['summarize.cjs','check-pairs.cjs'])cp.execFileSync(process.execPath,[path.join(__dirname,f),run],{stdio:'inherit'});
const old='output/host-opt-20261216-a/',prior=old+'serial-20261216-101139/';
const copies=new Map(fs.readdirSync(root).filter(f=>/\.(?:log|json|txt)$/.test(f)).map(f=>[f,root+'/'+f]));
copies.set('historical-cpu.log',prior+'cpu.log');copies.set('historical-summary.json',prior+'summary.json');
const inputs=[...copies.values(),old+'target/release/examples/report.exe',old+'run-sequential.ps1',
 'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf','aios-inference/examples/report.rs',
 ...['src-copy/examples/report.rs','pair-copy/examples/sky_pair.rs','pair-copy/src/look.rs','report.exe','sky_pair.exe','heads.bin','tails.bin'].map(f=>root+'/'+f),
 ...fs.readdirSync(__dirname).map(f=>path.join(__dirname,f))];
function sha(f){
 const h=crypto.createHash('sha256'),b=Buffer.alloc(1024*1024),fd=fs.openSync(f,'r');
 try{for(let n;(n=fs.readSync(fd,b,0,b.length,null))>0;)h.update(b.subarray(0,n));return h.digest('hex')}
 finally{fs.closeSync(fd)}
}
const hashes=inputs.map(f=>sha(f)+'  '+path.relative(process.cwd(),f).replaceAll('\\','/'));
fs.mkdirSync(dest);
for(const [name,file] of copies){
 fs.copyFileSync(file,dest+'/'+name,fs.constants.COPYFILE_EXCL);assert.equal(sha(file),sha(dest+'/'+name));
}
fs.writeFileSync(dest+'/sha256.txt',hashes.join('\n')+'\n');
fs.writeFileSync(dest+'/.gitignore','!*.log\n');
fs.writeFileSync(dest+'/.gitattributes','* -text\n');
console.log(dest,copies.size,'records verified');
