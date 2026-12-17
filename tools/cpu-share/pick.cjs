// Separate the wide vocabulary kernel from the grouped attention experiment.
// Keep the old attention code and the dev prediction policy above 8 slots.
const fs=require('fs'),assert=require('assert/strict'),root='output/cpu-share/';
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n');
assert(!fs.existsSync(root+'pick'));
fs.cpSync(root+'elastic',root+'pick',{recursive:true});
for(const [name,left,right] of [['core','#[inline(always)]\nfn expand_shared','impl<const N: usize> ModelState<N> {']]){
 const file=root+'pick/src/'+name+'.rs';
 const s=read(file),old=read(root+'dev/src/core.rs');
 const start=s.indexOf('// One KV vector is consumed'),end=s.indexOf(right,start);
 const a=old.indexOf('#[inline]\nfn dot128_f16'),b=old.indexOf(right,a);
 assert(start>0&&end>start&&a>0&&b>a&&s.indexOf(left)>0);
 const cut=s.lastIndexOf('#[cfg(feature="host")]\nfn small_shared',start);
 assert(cut>0);
 fs.writeFileSync(file,s.slice(0,cut)+old.slice(a,b)+s.slice(end));
}
fs.copyFileSync(root+'dev/src/look.rs',root+'pick/src/look.rs');
const policy=root+'pick/src/service.rs';
const text=read(policy).replace('if !narrow && active>=4{1}else{self.depth}','self.depth');
assert(!text.includes('if !narrow && active>=4'));
fs.writeFileSync(policy,text);
const harness=read('tools/cpu-share/final.cjs').replace("['main','dev','elastic']","['main','dev','pick']").replace('tools/cpu-share/final.cjs',root+'pick-run.cjs');
fs.writeFileSync(root+'pick-run.cjs',harness,{flag:'wx'});
