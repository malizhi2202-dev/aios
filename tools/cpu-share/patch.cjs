const fs=require('fs'),assert=require('assert/strict');
const base='output/cpu-share/',dir=base+'opt/';
assert(!fs.existsSync(dir));fs.cpSync(base+'dev',dir,{recursive:true});
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n');
const src=n=>read(__dirname+'/'+n+'.rs').trim();
function edit(file,fn){
 const f=dir+file+'.rs';
 let s=read(f);
 function replace(a,b){assert.equal(s.split(a).length,2,a);s=s.replace(a,()=>b)}
 fn(replace,s);fs.writeFileSync(f,s);
}
edit('src/core',(r,s)=>{
 const a=s.indexOf('        let h0 = total_heads * tid / nthreads;'),b=s.indexOf('\n    });\n}',a);
 assert(a>0&&b>a);
 r(s.slice(a,b),src('attend'));
 r('#[inline]\nfn dot128_f16',src('gqa')+'\n\n#[inline]\nfn dot128_f16');
 r('    fn device_pick(&mut self, _data:',`    fn wide_pick(&mut self,_data:&[u8],_act:&[Activation])->Option<[u32;64]>{None}
    fn trace_rows(&mut self,_layer:usize,_ids:&[u32],_act:&[Activation],_pos:Option<&[Position]>){}
    fn device_pick(&mut self, _data:`);
 r('backend.snapshot(&x,heads);',`backend.snapshot(&x,heads);
            if heads.len()>8 {
                for (slot,&i) in heads.iter().enumerate(){
                    head_activation(data,&mut x[i*H..][..H],&mut act[slot]);
                }
                if let Some(picks)=backend.wide_pick(data,&act[..heads.len()]){return picks;}
                // The fallback must consume the already normalized activations only once.
                for (chunk,out) in act[..heads.len()].chunks(B).zip(result.chunks_mut(B)){
                    out.copy_from_slice(&backend.device_pick(data,chunk).expect("host CPU output"));
                }
                return result;
            }`);
 for(const [norm,expr] of [['norm_quant_par(backend, x, weights(1475072, H), &mut self.hidden, act);','act,positions'],['norm_quant_par(backend, &x, weights(1475072, H), &mut hidden, &mut act);','&act,Some(positions)']]){
    r(norm,norm+'\n            backend.trace_rows(layer,ids,'+expr+');');
 }
});
edit('src/host/transposed',(r,s)=>{
 const a=s.lastIndexOf('#[target_feature',s.indexOf('unsafe fn run_q6_wide(')),b=s.indexOf('/// Dispatch any ',a);
 const old=s.slice(a,b);
 const wide=old.replace('fn run_q6_wide(','fn pick_q6_wide(')
   .replace('out: &mut [f32],\n    batch_stride: usize,','best: &mut [(f32,u32);64],')
   .replace('store_rem16(out.as_mut_ptr().add(t * batch_stride + r0), res, rem);','update_best16(res,r0,rem,&mut best[t]);');
 assert(wide.includes('update_best16(res'));
 r(old,old+wide+`
pub(super) fn shared_pick_supported()->bool{ matches!(active_isa(),Isa::Avx512Vnni) }
pub(super) fn shared_pick(mat:&Transposed,g0:usize,g1:usize,act:&[Activation],best:&mut [(f32,u32);64]){
    assert!(shared_pick_supported() && (9..=64).contains(&act.len()));
    let Transposed::Q6{blocks,rows,nb}=mat else{unreachable!()};
    unsafe{pick_q6_wide(blocks,*nb,*rows,g0,g1,act,best)}
}
`);
});
edit('src/host/cpu',r=>r('    pub(super) fn run_pick_transposed(',src('pool')+'\n    pub(super) fn run_pick_transposed('));
edit('src/host/mod',r=>{
 r('    saved:Vec<f32>,',`    pub audit_tiles:bool,pub tile_passes_saved:usize,pub shared_calls:usize,pub shared_heads:usize,
    pub counts:[[usize;4];36],
    saved:Vec<f32>,`);
 r('cpu_forecast, saved:',`audit_tiles:std::env::var("MATRIX_AUDIT").as_deref()==Ok("1"), tile_passes_saved:0,shared_calls:0,shared_heads:0,counts:[[0;4];36],
            cpu_forecast, saved:`);
 r('    fn device_pick(&mut self, data:',src('wide')+'\n'+src('probe')+'\n    fn device_pick(&mut self, data:');
});
edit('src/service',r=>{
 r('if self.depth>0 && used<=width {',`if self.depth>0 && used<=width && (used<width || counts.iter().any(|&v|v>0)) {`);
 r('super::look::choose_load(&offers[..n],active,used,width,self.depth,self.priced)',
   'super::look::choose_load(&offers[..n],active,used,width,if active>=4{1}else{self.depth},self.priced)');
});
edit('examples/paired_cpu',r=>{
 r('  let cpu0=rt.stats.cpu_rows;',`  rt.counts=[[0;4];36];rt.tile_passes_saved=0;rt.shared_calls=0;rt.shared_heads=0;
  let cpu0=rt.stats.cpu_rows;`);
 r('  for step in steps{',`  log.push_str(&format!("TILES\t{}\t{}\t{}\n",rt.shared_calls,rt.shared_heads,rt.tile_passes_saved));
  if rt.audit_tiles{log.push_str(&format!("MATRIX\t{:?}\n",rt.counts));}
  for step in steps{`);
});
