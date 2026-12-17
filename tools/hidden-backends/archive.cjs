const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const root=path.resolve('output',process.argv[2]||'hidden-backends-v1');
const read=f=>fs.readFileSync(f,'utf8').trim();
const set=read(root+'/set.txt'),id=path.basename(set).slice(0,4);
assert(/^\d{4}$/.test(id));
const dest='docs/benchmark/inference-sets/records/'+id+'-hidden-backends';
assert(!fs.existsSync(dest));
function rows(f,round){
 return read(f).split(/\r?\n/).filter(l=>l.startsWith('ROW\t'+round+'\t')).map(l=>l.split('\t').filter((_,i)=>[2,3,4,5,6,9,10,12].includes(i)));
}
const files=['set.txt','report.html','host-test.log','no-default-test.log','isolation-build.log','tails.bin',
 'paired-build.log','cpu/paired.log','cpu/paired.json'];
const sources=dir=>fs.readdirSync(dir,{withFileTypes:true}).flatMap(f=>f.isDirectory()?sources(dir+'/'+f.name):[dir+'/'+f.name]);
const prior='docs/benchmark/inference-sets/records/0013-hidden-heads/';
const controls={};
for(const name of ['cpu','packed','tensor']){
 const sub=root+'/'+name;
 const {runs,mismatch}=JSON.parse(read(sub+'/results.json'));
 assert.equal(mismatch.length,0);assert.equal(runs.length,4);
 const same=rows(sub+'/00-base.txt',0);
 assert.equal(same.length,33);
 assert.deepEqual(rows(sub+'/control.log',0),same);
 const smoke=rows(root+'/smoke-'+name+'.log',0);
 assert.equal(smoke.length,33);
 if(name==='tensor'){
  const compact=v=>v.map(r=>r.filter((_,i)=>i!==5&&i!==6));
  assert.deepEqual(compact(smoke),compact(rows(prior+'00-base.txt',0)));
 }
 const isolation=['base','adaptive'].map(k=>read(sub+'/isolation-'+k+'.log').split(/\r?\n/));
 assert(isolation.every(v=>v.length===2&&v[0].includes('cross_workspace_hits=0')&&v[1].startsWith('confirmed=')));
 assert.equal(isolation[0][1],isolation[1][1]);
 files.push('smoke-'+name+'.log','smoke-'+name+'.err',
  ...['results.json','diagnostics.json','control.log','control.err','isolation-base.log','isolation-base.err','isolation-adaptive.log','isolation-adaptive.err',
  ...runs.flatMap(r=>[r.file,r.file.replace('.txt','.csv')])].map(s=>name+'/'+s));
 controls[name]=same;
}
for(const [a,b] of [['cpu','packed'],['cpu','tensor'],['packed','tensor']]){
 const diff=controls[a].slice(0,32).map((x,i)=>x[7]===controls[b][i][7]?null:i).filter(n=>n!==null);
 console.log('Different original answers',a,b,diff.length,diff);
}
const retry=JSON.parse(read(root+'/packed3/results.json'));
assert(retry.retry&&retry.mismatch.length===0&&retry.runs.length===4);
for(const [i,f] of ['00-base.txt','01-cap3.txt','02-cap3.txt','03-base.txt'].entries()){
 assert.equal(f,retry.runs[i].file);
 for(const round of [0,1]){
  const orig=rows(root+'/packed/00-base.txt',round),current=rows(root+'/packed3/'+f,round);
  const select=rs=>rs.map(r=>r.filter((_,i)=>i!==5&&i!==6));
  assert.deepEqual(select(current),select(orig));
  if(f.endsWith('-base.txt'))assert.deepEqual(orig,current);
 }
 files.push('packed3/'+f,'packed3/'+f.replace('.txt','.csv'));
}
files.push('packed3/results.json','packed3/diagnostics.json');
for(const log of ['host-test.log','no-default-test.log'])assert.match(read(root+'/'+log),/test result: ok\. \d+ passed; 0 failed/);
const inputs=[set,'tools/New-InferenceSet.cjs','models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf',
 'output/engine-next-1216/verified-target/workload.exe','docs/benchmark/inference-sets/0013-4b2bde29a20ec4e2.tsv',prior+'00-base.txt',
 prior+'heads.bin',prior+'suffix.bin',...Array.from({length:10},(_,i)=>prior+String(i+1).padStart(4,'0')+'.txt'),
 ...sources(__dirname),...sources('tools/hidden-heads'),...sources(root+'/bench-src'),
 ...[...files,'heads.bin','bench.exe','target/release/examples/isolation.exe','paired-target/release/examples/paired.exe',
 'paired-src/src/look.rs','paired-src/examples/paired.rs'].map(f=>root+'/'+f)];
function sha(f){
 const fd=fs.openSync(f,'r'),buf=Buffer.alloc(1024*1024),h=crypto.createHash('sha256');
 try{for(let n;(n=fs.readSync(fd,buf,0,buf.length,null))>0;)h.update(buf.subarray(0,n));return h.digest('hex')}
 finally{fs.closeSync(fd)}
}
const hashes=inputs.map(f=>sha(f)+'  '+path.relative(process.cwd(),f).replaceAll('\\','/'));
assert.equal(sha(prior+'heads.bin'),sha(root+'/heads.bin'));
fs.mkdirSync(dest);
for(const f of files){
 fs.mkdirSync(path.dirname(dest+'/'+f),{recursive:true});
 fs.copyFileSync(root+'/'+f,dest+'/'+f,fs.constants.COPYFILE_EXCL);
 assert.equal(sha(dest+'/'+f),sha(root+'/'+f));
}
fs.writeFileSync(dest+'/sha256.txt',hashes.join('\n')+'\n');
fs.writeFileSync(dest+'/.gitattributes','* -text\n');
fs.writeFileSync(dest+'/.gitignore','!*.log\n!*.bin\n!*.err\n');
console.log(dest,files.length,'files',hashes.length,'hashes');
