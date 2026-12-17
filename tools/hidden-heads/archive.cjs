const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const root=path.resolve('output',process.argv[2]||'hidden-heads'),train=path.resolve('output',process.argv[3]||'hidden-heads');
const read=f=>fs.readFileSync(f,'utf8').trim();
const set=read(root+'/set.txt'),id=path.basename(set).slice(0,4);
assert(/^\d{4}$/.test(id));
const dest='docs/benchmark/inference-sets/records/'+id+'-hidden-heads';
assert(!fs.existsSync(dest));
const {runs,mismatch}=JSON.parse(read(root+'/results.json'));
assert.equal(mismatch.length,0);assert.equal(runs.length,14);
function rows(f){return read(f).split(/\r?\n/).filter(l=>l.startsWith('ROW\t0\t')).map(l=>l.split('\t').filter((_,i)=>[2,3,4,5,6,9,10,12].includes(i)))}
const now=rows(root+'/00-base.txt');
assert.equal(now.length,33);assert.deepEqual(rows(root+'/control.log'),now);
const subset=arr=>arr.map(r=>r.filter((_,i)=>i!==5&&i!==6));
assert.equal(rows(train+'/smoke.txt').length,33);
assert.deepEqual(subset(rows(train+'/smoke.txt')),subset(rows(train+'/0012.txt')));
const files=[...runs.flatMap(r=>[r.file,r.file.replace('.txt','.csv')]),'control.log','control.err','set.txt','report.html','results.json','diagnostics.json'];
const history=Array.from({length:12},(_,i)=>String(i+1).padStart(4,'0'));
if(root===train)files.push('holdout.csv','fit.txt','host-test.log','no-default-test.log','smoke.txt','smoke.err','heads.bin','suffix.bin',
 ...history.flatMap(n=>[n+'.txt',n+'.err']));
else for(const f of ['heads.bin','suffix.bin','bench.exe'])assert.equal(sha(root+'/'+f),sha(train+'/'+f));
for(const log of ['host-test.log','no-default-test.log'])assert.match(read(train+'/'+log),/test result: ok\. \d+ passed; 0 failed/);
const sources=dir=>fs.readdirSync(dir,{withFileTypes:true}).flatMap(f=>f.isDirectory()?sources(dir+'/'+f.name):[dir+'/'+f.name]);
const original=history.map(n=>'docs/benchmark/inference-sets/'+fs.readdirSync('docs/benchmark/inference-sets').find(f=>f.startsWith(n+'-')&&f.endsWith('.tsv')));
const inputs=new Set([set,...original,'tools/New-InferenceSet.cjs','models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf',
 'output/engine-next-1216/verified-target/workload.exe',...sources(__dirname),...sources(train+'/bench-src'),...sources(train+'/collect-src'),
 ...[...files,'bench.exe','heads.bin','suffix.bin'].map(f=>root+'/'+f),...[...history.map(n=>n+'.bin'),'collect.exe','fit.exe'].map(f=>train+'/'+f)]);
function sha(f){
 const fd=fs.openSync(f,'r'),buf=Buffer.alloc(1024*1024),h=crypto.createHash('sha256');
 try{for(let n;(n=fs.readSync(fd,buf,0,buf.length,null))>0;)h.update(buf.subarray(0,n));return h.digest('hex')}
 finally{fs.closeSync(fd)}
}
const hashes=[...inputs].map(f=>sha(f)+'  '+path.relative(process.cwd(),f).replaceAll('\\','/'));
fs.mkdirSync(dest);
for(const f of files){
 fs.copyFileSync(root+'/'+f,dest+'/'+f,fs.constants.COPYFILE_EXCL);
 assert.equal(sha(dest+'/'+f),sha(root+'/'+f));
}
fs.writeFileSync(dest+'/sha256.txt',hashes.join('\n')+'\n');
fs.writeFileSync(dest+'/.gitattributes','* -text\n');
fs.writeFileSync(dest+'/.gitignore','!*.log\n!*.bin\n!*.err\n');
console.log(dest,files.length,'files',hashes.length,'hashes');
