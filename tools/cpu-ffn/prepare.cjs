const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const name=process.argv[2],probe=name==='probe';
assert(['probe','block','fast'].includes(name));
const dir='output/cpu-ffn/'+name,base='output/cpu-share/';
const read=p=>fs.readFileSync(p,'utf8').replaceAll('\r\n','\n');
const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
for(const line of read(base+'holdout/frozen.txt').trim().split('\n')){
 const [h,p]=line.split('  ');
 if(p.startsWith(base+'pick/')||p.endsWith('.exe')||p.endsWith('.bin'))assert.equal(sha(p),h,p);
}
assert(!fs.existsSync(dir));fs.cpSync(base+'pick',dir,{recursive:true});
const file=dir+'/src/host/transposed.rs';
let s=read(file);
const extract=(a,b)=>{let i=s.indexOf('unsafe fn '+a+'(');if(i<0)i=s.indexOf('unsafe fn '+a+'<');i=s.lastIndexOf('#[target_feature',i);
 const j=s.indexOf('\n}',i);assert(i>0&&j>i&&s.slice(i,j).includes('fn '+a));return s.slice(i,j+2).replaceAll(a,b)};
const replace=(a,b)=>{assert.equal(s.split(a).length,2,a);s=s.replace(a,()=>b)};
const mode='TEST_MODE.load(std::sync::atomic::Ordering::Relaxed)';
let extra=read(__dirname+'/scaled.rs')+'\n';
for(const suffix of ['q6','pick']){
 const fn='run_'+suffix+'_n',alt='joint_'+suffix;
 extra+=extract(fn,alt).replace('q6_group_n::<N>','scaled::<N>')+'\n';
}
function q4(k){
 const names=['q4_blk_wide','q4_group_wide','run_q4_wide','run_swiglu_wide'];
 let data=names.map(n=>extract(n,n)).join('\n');
 for(const n of names)data=data.replaceAll(n,n+k);
 data=data.replace('8.. => inner!(8),',k+'.. => inner!('+k+'),\n                8.. => inner!(8),').replace('CHUNK_G: usize = 8','CHUNK_G: usize = 4');
 return data;
}
const projection='blocks, *nb, *rows, g0, g1, acts, out, batch_stride';
const fused='gb, ub, *nb, *rows, g0, g1, acts, out';
if(probe){
 extra+='static TEST_MODE:std::sync::atomic::AtomicUsize=std::sync::atomic::AtomicUsize::new(0);\n'+read(__dirname+'/probe.rs');
 extra+=q4(12)+'\n'+q4(16)+'\n';
 for(const [f,args] of [['run_q4_wide',projection],['run_swiglu_wide',fused]]){
   const old='_ => unsafe { '+f+'('+args+') },';
   replace(old,[12,16].map((k,i)=>'_ if acts.len()>8 && '+mode+'=='+(i+1)+' => unsafe { '+f+k+'('+args+') },').join('\n')+'\n'+old);
 }
 replace('8 => go_q4!(blocks, *nb, *rows, 8),','8 if '+mode+'==1 => unsafe{run_q4_wide('+projection+')},\n            8 => go_q4!(blocks, *nb, *rows, 8),');
 replace('8 => go!(8),\n        _ if acts.len()>8','8 if '+mode+'==1 => unsafe{run_swiglu_wide('+fused+')},\n        8 => go!(8),\n        _ if acts.len()>8');
}
for(let n=5;n<=8;n++){
 const old=n+' => go_q6_hi!(blocks, *nb, *rows, '+(n-4)+'),';
 const joint='unsafe {joint_q6::<'+n+'>('+projection+')},';
 if(probe)replace(old,n+' if '+mode+'==1 => '+joint+'\n            '+n+' if '+mode+'==2 => go_q6!(blocks, *nb, *rows, '+n+'),\n            '+old);
}
const {blocked,wide}=require('./blocks.cjs');
if(name==='block'){
 extra+='static TEST_MODE:std::sync::atomic::AtomicUsize=std::sync::atomic::AtomicUsize::new(0);\n'+read(__dirname+'/probe.rs').replace(/for &n in if six.*\{/,'for &n in &[9,12,15,16,22,24,32,48,64] {');
 extra+=blocked(extract,8)+blocked(extract,6)+wide(extract,'run_q6_wide','mul8',8)+wide(extract,'run_q6_wide','mul12',12);
 for(const [f,args,variants] of [['run_q4_wide',projection,['run_q4_wide8','run_q4_wide6']],['run_swiglu_wide',fused,['run_swiglu_wide8','run_swiglu_wide6']],['run_q6_wide',projection,['mul8','mul12']]]){
   const old='_ => unsafe { '+f+'('+args+') },';
   replace(old,variants.map((v,i)=>'_ if '+mode+'=='+(i+1)+' => unsafe { '+v+'('+args+') },').join('\n')+'\n'+old);
 }
}
if(name==='fast'){
 // Preserve the single-token path. Specialize the fused FFN pair and
 // Down only. Q6 output selection uses the same 5..8 position kernel.
 extra+=blocked(extract,8)+wide(extract,'run_q6_wide','mul8',8);
 for(let n=5;n<=8;n++){
   const old=n+' => go_q6_hi!(blocks, *nb, *rows, '+(n-4)+'),';
   replace(old,n+' if *nb==38 => unsafe {joint_q6::<'+n+'>('+projection+')},\n            '+old);
   const orig=n+' => unsafe { run_pick_4_plus::<'+(n-4)+'>(blocks, *nb, *rows, g0, g1, acts, best) },';
   replace(orig,n+' => unsafe { joint_pick::<'+n+'>(blocks, *nb, *rows, g0, g1, acts, best) },');
 }
 for(const [f,args,cond,v] of [['run_q4_wide',projection,'*nb==38 && acts.len()<=32','run_q4_wide8'],['run_swiglu_wide',fused,'acts.len()<=32','run_swiglu_wide8'],['run_q6_wide',projection,'*nb==38 && acts.len()<=32','mul8']]){
   const old='_ => unsafe { '+f+'('+args+') },';
   replace(old,'_ if '+cond+' => unsafe { '+v+'('+args+') },\n            '+old);
 }
 replace('for batch in [1, 2, 3, 4, 5, 8, 17] {','for batch in [1,2,3,4,5,6,7,8,9,12,15,16,17,22,24,31,32,33,48,64] {');
}
fs.writeFileSync(file,s+'\n'+extra+'\n');
