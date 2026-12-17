// Instrument a disposable copy, never the binary used for wall-clock tests.
const fs=require('node:fs'),assert=require('node:assert/strict');
const root='output/cpu-ffn',dir=root+'/audit';
assert(!fs.existsSync(dir));fs.cpSync(root+'/fast',dir,{recursive:true});
const write=(f,build)=>{
 const p=dir+'/'+f,orig=fs.readFileSync(p,'utf8').replaceAll('\r\n','\n');
 const result=build(orig);assert.notEqual(result,orig);fs.writeFileSync(p,result);
};
write('src/host/transposed.rs',s=>{
 const active='super::NEW_PATH.load(std::sync::atomic::Ordering::Relaxed)';
 let changed=0;
 s=s.replace(/( +)([5-8]|_) if (.*) => unsafe \{ *(joint_q6|run_q4_wide8|run_swiglu_wide8|mul8)/g,(_,sp,n,guard,f)=>{
   changed++;return sp+n+' if '+guard+' && '+active+' => unsafe { '+f;
 });
 assert.equal(changed,7);
 for(let n=5;n<=8;n++){
   const orig=n+' => unsafe { joint_pick::<'+n+'>';
   assert(s.includes(orig));s=s.replace(orig,n+' if !'+active+' => unsafe { run_pick_4_plus::<'+(n-4)+'>(blocks,*nb,*rows,g0,g1,acts,best) },\n        '+orig);
 }
 return s;
});
write('src/host/mod.rs',s=>{
 const replace=(a,b)=>{assert.equal(s.split(a).length,2);s=s.replace(a,()=>b);};
 replace('pool.run_transposed(t, j.act, out);',
 'if j.cols==9728 && (if SIX{5}else{9}..=32).contains(&batch){\n'+
 '    compare_ffn(if SIX{1}else{2},batch,out,|y|pool.run_transposed(t,j.act,y));\n'+
 ' }else{pool.run_transposed(t,j.act,out);}');
 replace('self.cpu\n                    .as_mut()\n                    .unwrap()\n                    .run_swiglu_transposed(act, g, u, out);',
 'let pool=self.cpu.as_mut().unwrap();\n'+
 ' if (9..=32).contains(&act.len()){compare_ffn(0,act.len(),out,|y|pool.run_swiglu_transposed(act,g,u,y));}\n'+
 ' else{pool.run_swiglu_transposed(act,g,u,out);}');
 replace('let ids = self.cpu.as_mut().unwrap().run_pick_transposed(act, t);',
 'let pool=self.cpu.as_mut().unwrap(); let mut ids=[0u32;8];\n'+
 ' if (5..=8).contains(&act.len()){compare_ffn(3,act.len(),&mut ids[..act.len()],|y|y.copy_from_slice(&pool.run_pick_transposed(act,t)[..act.len()]));}\n'+
 ' else{ids=pool.run_pick_transposed(act,t);}');
 return s+'\n'+fs.readFileSync(__dirname+'/audit.rs','utf8');
});
write('examples/paired_cpu.rs',s=>s.replace('println!("{log}END")','aios_inference::host::flush_ffn();println!("{log}END")'));
