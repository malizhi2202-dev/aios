const fs=require('fs'),cp=require('child_process'),path=require('path'),assert=require('assert/strict'),crypto=require('crypto');
const root='output/cpu-share/',from='output/cpu-load/',base='d05af3d';
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const orig='docs/benchmark/inference-sets/records/0018-cpu-load/';
const manifest=fs.readFileSync(orig+'sha256.txt','utf8').trim().split(/\r?\n/).map(l=>l.split('  '));
assert.equal(sha(orig+'frozen.txt'),manifest.find(a=>a[1]===orig+'frozen.txt')[0]);
fs.mkdirSync(root);
const git=(...args)=>cp.execFileSync('git',args,{maxBuffer:24*1024**2});
for(const line of fs.readFileSync(orig+'frozen.txt','utf8').trim().split(/\r?\n/)){
 const [h,f]=line.split('  ');
 if(!f.startsWith(from+'bench-src/')&&![from+'heads.bin',from+'tails.bin'].includes(f))continue;
 assert.equal(h,sha(f)); const dst=f.replace(from+'bench-src/',root+'dev/').replace(from,root);fs.mkdirSync(path.dirname(dst),{recursive:true});fs.copyFileSync(f,dst);
}
for(const f of git('ls-tree','-r','--name-only',base,'aios-inference').toString().trim().split('\n')){
 const dst=f.replace('aios-inference/',root+'main/');
 fs.mkdirSync(path.dirname(dst),{recursive:true});fs.writeFileSync(dst,git('show',base+':'+f));
}
const driver=fs.readFileSync('tools/cpu-share/bench.rs','utf8');
fs.writeFileSync(root+'main/examples/paired_cpu.rs',driver.replace('// STATE','let mut state=aios_inference::host::server_state();').replace('// INIT','let mut s=Service::new(&mut state,m.bytes());'));
fs.writeFileSync(root+'dev/examples/paired_cpu.rs',driver.replace('// STATE','aios_inference::look::init(); aios_inference::look::switch(true); let mut state=aios_inference::host::allocate_state::<8192>();').replace('// INIT','let mut s=Service::<8192,64,2048>::cpu_load(&mut state,m.bytes(),c);s.decode_cap=c.max(8);').replace('// EXTRA','log.push_str(&format!("HEAD\\t{}\\t{}\\t{}\\t{}\\n",st.head_ns,st.offered,st.verified,st.reads));'));
