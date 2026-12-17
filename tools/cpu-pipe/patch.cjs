const fs=require('fs'),assert=require('assert/strict');
const base='output/cpu-pipe/',dst=base+'pipe';
assert(!fs.existsSync(dst));fs.cpSync(base+'flow',dst,{recursive:true});
const read=p=>fs.readFileSync(p,'utf8').replaceAll('\r\n','\n');
const tool=f=>read(__dirname+'/'+f);
function patch(f,fn){
 const p=dst+'/src/'+f,s=read(p);
 const z=fn(s);assert.notEqual(z,s);fs.writeFileSync(p,z);
}
function once(s,a,b){assert.equal(s.split(a).length,2,a);return s.replace(a,()=>b);}
patch('core.rs',s=>{
 s=once(s,'unsafe fn exp_avx2','pub(crate) unsafe fn exp_avx2');
 s=once(s,'    fn fused_swiglu(','    fn stream_ffn(&mut self,_data:&[u8],_a:&mut [Activation],_offset:usize,_out:&mut [f32])->bool{false}\n    fn fused_swiglu(');
 for(const [a,o,b] of [['act','&mut self.gate[..count * F]','&self.gate'],['&mut act','&mut gate_buf','&gate_buf']]){
   const key='if !backend.fused_swiglu(\n                data,\n                '+(a==='act'?'act':'&act')+',';
   s=once(s,key,'if !backend.stream_ffn(data,'+a+',offset+gate,'+o+'){\n            '+key);
   const q='quant_par(backend, '+a+', '+b+', F);';
   s=once(s,q,q+'\n            }');
 }
 return s;
});
patch('kernel.rs',s=>{
 const start=s.indexOf('            self.step = peak / 8191.;',s.indexOf('unsafe fn quantize_avx2'));
 const end=s.indexOf('\n        }\n    }',start);assert(start>0&&end>start);
 return s.slice(0,end+16)+'\n    #[cfg(target_feature="avx2")]\n    pub(crate) unsafe fn quantize_peak(&mut self,x:&[f32],peak:f32){\n        use core::arch::x86_64::*;\n        unsafe{\n'+s.slice(start,end)+'\n        }\n    }\n'+s.slice(end+16);
});
patch('host/mod.rs',s=>{
 const key='let need = transposed::Transposed::bytes_needed(rows, cols, six);';
 s=once(s,key,key+'\n            let expand=transposed::expand_needed(rows,cols,six);\n            let need=need+if expand{rows*cols/2}else{0};');
 const place='self.stats.repacked_bytes += rep.byte_len();';
 s=once(s,place,'let mut rep=rep;\n                if expand{rep.expand();assert_eq!(need,rep.byte_len());}\n                '+place);
 return once(s,'    fn fused_swiglu(',tool('hook.rs')+'\n    fn fused_swiglu(');
});
patch('host/cpu.rs',s=>once(s,'    fn dispatch_threads(','    pub(super) fn dispatch_threads('));
patch('host/transposed.rs',s=>{
 function kernel(name){
   const i=s.indexOf('unsafe fn '+name+'('),j=s.indexOf('unsafe fn '+name+'<');
   const k=Math.max(i,j);assert(k>0,name);
   return s.slice(s.lastIndexOf('#[target_feature',k),s.indexOf('\n}',k)+2)+'\n';
 }
 const policy=tool('policy.rs');
 let expanded=['q4_blk_n','q4_group_n','q4_blk_wide','q4_group_wide'].map(kernel).join('\n')+policy.slice(policy.lastIndexOf('#[target_feature'));
 expanded=expanded.replaceAll('Q4_16x2','Expanded').replace(/\b(q4_blk_n|q4_group_n|q4_group_wide|q4_blk_wide|split_tile)\b/g,'expanded_$1')
 .replace(/let raw = unsafe \{ _mm256_load_si256\(blk.qs\[c\]\[p\].*?\n.*?\n.*?\n/g,part=>{
  const load=j=>'_mm512_cvtepu8_epi16(unsafe{_mm256_load_si256(blk.pairs[c][p]['+j+'].as_ptr().cast())})';
  return ['lo','hi'].map((k,j)=>(part.includes('let wlo')?'let w'+k:'w'+k+'[p]')+'='+load(j)+';\n').join('');
 }).replaceAll('mask: __m256i','_mask: __m256i');
 assert(!expanded.includes('.qs[')&&expanded.includes('expanded_split_tile')&&expanded.match(/blk\.pairs/g).length===4);
 const down=kernel('run_q4_wide8').replace('run_q4_wide8','pipe_down').replace('blocks: &[Q4_16x2],','mat:&Transposed,').replace('nb: usize,','w:usize,').replace('cache8(&blocks[rg * nb..(rg + 1) * nb], acts, &mut tot)','project_tile(mat,rg,acts,w,&mut tot)');
 const gate=kernel('run_swiglu_wide8').replace('run_swiglu_wide8','pipe_gate').replaceAll('&[Q4_16x2]','&Transposed').replace('nb: usize,','w:usize,').replace(/cache8\(&([gu]b)\[.*?\], acts, &mut tot\)/g,'project_tile($1,rg,acts,w,&mut tot)');
 assert(!down.includes('cache8')&&!gate.includes('cache8'));
 s=once(s,'blocks: Vec<Q4_16x2>,','blocks: Vec<Q4_16x2>,\n        cached:Vec<Expanded>,');
 s=s.replaceAll('            tiled,\n        }','            tiled,\n            cached:Vec::new(),\n        }').replace(/(            tiled: (?:true|false),\n)(        \})/g,'$1            ..\n$2');
 s=once(s,'Self::Q4 { blocks, .. } => blocks.len() * std::mem::size_of::<Q4_16x2>(),','Self::Q4 { blocks,cached, .. } => blocks.len()*std::mem::size_of::<Q4_16x2>()+cached.len()*std::mem::size_of::<Expanded>(),');
 const q='    macro_rules! go_q4 {';
 s=once(s,q,'    if let Transposed::Q4{cached,rows:2560,nb:38,tiled:false,..}=mat{\n        let w=width(acts.len(),true,pipe_mode()&2!=0);\n        if !cached.is_empty()||w!=width(acts.len(),true,false){return unsafe{pipe_down(mat,w,2560,g0,g1,acts,out,batch_stride)};}\n    }\n'+q);
 const h=s.indexOf('    let (',s.indexOf('fn run_swiglu_groups_avx512('));assert(h>0);
 s=s.slice(0,h)+'    if let Transposed::Q4{cached,rows:9728,nb:10,tiled:false,..}=gate{\n        let w=width(acts.len(),false,pipe_mode()&2!=0);\n        if !cached.is_empty()||w!=width(acts.len(),false,false){return unsafe{pipe_gate(gate,up,w,9728,g0,g1,acts,out)};}\n    }\n'+s.slice(h);
 return [s,policy,expanded,down,gate,tool('stream.rs'),tool('proof.rs')].join('\n');
});
