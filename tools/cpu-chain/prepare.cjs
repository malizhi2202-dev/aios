const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const name=process.argv[2]||'cpu-chain';
assert(/^[\w-]+$/.test(name));
const root='output/'+name,original='output/hidden-backends-v1',src=root+'/bench-src';
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n');
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const hashes=new Map(read('docs/benchmark/inference-sets/records/0015-hidden-backends/sha256.txt').trim().split('\n').map(l=>l.split('  ').reverse()));
const verify=f=>assert.equal(sha(f),hashes.get(f),f);
for(const f of ['heads.bin','tails.bin'])verify(original+'/'+f);
const orig=original+'/paired-src/';
for(const fn of fs.readdirSync(orig,{recursive:true})){
 const f=orig+fn.replaceAll('\\','/');
 if(!fs.statSync(f).isFile())continue;
 if(hashes.has(f))verify(f);else {
  const ref=f.replace('/paired-src/','/bench-src/');verify(ref);assert.equal(sha(f),sha(ref),f);
 }
}
fs.mkdirSync(root);fs.cpSync(orig,src,{recursive:true});
for(const f of ['heads.bin','tails.bin'])fs.copyFileSync(original+'/'+f,root+'/'+f);
function patch(file,changes){
 let s=read(file);
 for(const [a,b] of changes){assert.equal(s.split(a).length,2,a);s=s.replace(a,()=>b)}
 fs.writeFileSync(file,s);
}

