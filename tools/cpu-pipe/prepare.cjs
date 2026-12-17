const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const root='output/cpu-pipe',prev='output/cpu-ffn/fresh/';
assert(!fs.existsSync(root),'keep prior experiments');
const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const archive='docs/benchmark/inference-sets/records/0022-cpu-ffn';
assert.equal(sha(prev+'frozen.txt'),sha(archive+'/fresh/frozen.txt'));
for(const l of fs.readFileSync(prev+'frozen.txt','utf8').trim().split(/\r?\n/)){
 const [h,p]=l.split('  ');
 if(p.startsWith('output/'))assert.equal(sha(p),h,p);
}
fs.mkdirSync(root);
for(const k of ['main','flow']){
 const src=k==='main'?'output/cpu-share/main':'output/cpu-ffn/flow';
 fs.cpSync(src,root+'/'+k,{recursive:true});
 const f=root+'/'+k+'/examples/paired_cpu.rs';
 const s=fs.readFileSync(f,'utf8');
 assert(s.includes('Policy::Cpu,4096,3072,3'));
 fs.writeFileSync(f,s.replace('Policy::Cpu,4096,3072,3','Policy::Cpu,4096,4096,3'));
}
for(const n of ['heads.bin','tails.bin'])fs.copyFileSync('output/cpu-share/'+n,root+'/'+n);
