const fs=require('node:fs'),cp=require('node:child_process'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve('output',process.argv[2]||'hidden-backends'),dir=root+'/bench-src';
assert.equal(path.dirname(root),path.resolve('output'));
fs.mkdirSync(root);fs.mkdirSync(dir);
for(const f of ['src','examples','Cargo.toml','Cargo.lock'])fs.cpSync('aios-inference/'+f,dir+'/'+f,{recursive:true});
function patch(file,changes){
 const name=dir+'/'+file;let s=fs.readFileSync(name,'utf8').replaceAll('\r\n','\n');
 for(const [a,b] of changes){assert.equal(s.split(a).length,2,a);s=s.replace(a,()=>b)}
 fs.writeFileSync(name,s)
}
const code=f=>fs.readFileSync(__dirname+'/'+f,'utf8').replaceAll('\r\n','\n').trim();
// Derive the longer tails solely from training answers. Verify the original
// keys and first seven suffix ids word for word before extending the horizon.
const original='docs/benchmark/inference-sets/records/0013-hidden-heads/';
fs.copyFileSync(original+'heads.bin',root+'/heads.bin');
const short=fs.readFileSync(original+'suffix.bin'),long=Buffer.alloc(short.length*2,255);
let offset=0;
for(let i=1;i<=10;i++){
 const rows=fs.readFileSync(original+String(i).padStart(4,'0')+'.txt','utf8').split(/\r?\n/).filter(l=>l.startsWith('ROW\t')).slice(0,32);
 assert.equal(rows.length,32);
 for(const row of rows){
  const ids=JSON.parse(row.split('\t')[12]);
  for(let j=0;j+2<ids.length;j++){
   for(let k=0;k<16 && j+k<ids.length;k++)long.writeUInt32LE(ids[j+k],offset+4*k);
   assert(short.subarray(offset/2,offset/2+32).equals(long.subarray(offset,offset+32)));
   offset+=64;
  }
 }
}
assert.equal(offset,long.length);
fs.writeFileSync(root+'/tails.bin',long,{flag:'wx'});
// Reuse the old workload, time boundaries and verification counters.
require('../hidden-heads/instrument.cjs')({patch,dir,fs});
fs.copyFileSync(__dirname+'/predict.rs',dir+'/src/look.rs');
patch('src/core.rs',[
 ['    fn prefill(\n','    fn snapshot(&mut self,_x:&[f32],_heads:&[usize]){}\n    fn hidden_row(&self,_row:usize,_out:&mut[f32;2560]){unreachable!()}\n    fn prefill(\n'],
 ['        for (slot, &i) in heads.iter().enumerate() {\n            head_activation','        backend.snapshot(&x,heads);\n        for (slot, &i) in heads.iter().enumerate() {\n            head_activation'],
 ['        for (slot, &i) in indices.iter().enumerate() {\n            let x = &mut self.x','        backend.snapshot(&self.x,indices);\n        for (slot, &i) in indices.iter().enumerate() {\n            let x = &mut self.x']
]);
patch('src/host/mod.rs',[
 ['    cpu_forecast: usize,','    cpu_forecast: usize,\n    saved:Vec<f32>, valid_rows:u64,'],
 ['            cpu_forecast,','            cpu_forecast, saved:Vec::new(),valid_rows:0,'],
 ['    fn prefill(\n',code('state.rs')+'\n    fn prefill(\n']
]);
patch('src/host/resident.rs',[
 ['    fn compute(\n',[
  '    pub(in crate::host) fn copy_hidden(&self,d:&Device,row:usize,out:&mut[f32;2560])->Result<(),String>{',
  '        let addr=if let Some(t)=&self.tensor {assert!(row<192);t.workspace+HIDDEN_OFFSET as u64}',
  '          else {assert!(self.packed && row<8);d.x};',
  '        check!((d.driver.cuMemcpyDtoH_v2)(out.as_mut_ptr().cast(),addr+(row*10240) as u64,10240));Ok(())',
  '    }','    fn compute('].join('\n')],
 ['        d.launch(self.top, b, partials, &mut [d.scratch, d.x])?;\n        check!((d.driver.cuMemcpyDtoH_v2)(\n            ids.as_mut_ptr().cast(),\n            d.x,',[
 '        // Packed leaves its hidden vectors in d.x. Write winners outside the partials.',
 '        let winners=if self.packed && self.tensor.is_none() && crate::look::enabled(){',
 '            assert!(b*partials as usize*8<=65536 && 65536+b*4<=d.capacity);d.scratch+65536',
 '        }else{d.x};',
 '        d.launch(self.top,b,partials,&mut [d.scratch,winners])?;',
 '        check!((d.driver.cuMemcpyDtoH_v2)(',
 '            ids.as_mut_ptr().cast(),','            winners,'].join('\n')]
]);
const svc=dir+'/src/service.rs';
fs.writeFileSync(svc,fs.readFileSync(svc,'utf8').replaceAll('last_hidden:None,','last_hidden:None,look_misses:0,'));
patch('src/service.rs',[
 ['last_hidden:Option<usize>,','last_hidden:Option<usize>,look_misses:u8,'],
 ['pub corrections: usize,','pub corrections: usize, pub extra:usize, pub depths:[usize;16], pub verified:usize,'],
 ['                    #[cfg(feature="host")]\n                    if wide {attempts[i]=super::look::propose(backend,r.last_hidden,context,dst,&mut self.stats);}\n',''],
 ['        self.stats.peak_decoders =',code('schedule.rs')+'\n        self.stats.peak_decoders ='],
 ['                self.stats.new_hit+=usize::from(first);','                r.look_misses=if first{0}else{r.look_misses.saturating_add(1)};\n                self.stats.new_hit+=usize::from(first);'],
 ['                self.stats.accepted += 1;', '                #[cfg(feature="host")] if attempts[i].is_some_and(|a|j-head<a.used){self.stats.verified+=1;}\n                self.stats.accepted += 1;']
]);
const old='rt.stats.projection_bytes,rt.stats.tiled_projection_bytes]';
const more=',s.stats.extra as u64,s.stats.verified as u64,rt.stats.cpu_rows as u64,rt.stats.gpu_rows as u64,rt.stats.mapped_bytes as u64,rt.stats.file_bytes as u64,'+Array.from({length:15},(_,i)=>'s.stats.depths['+(i+1)+'] as u64').join(',')+']';
const w=dir+'/examples/workload.rs',src=fs.readFileSync(w,'utf8');
assert.equal(src.split(old).length,3);
fs.writeFileSync(w,src.replaceAll(old,old.slice(0,-1)+more).replace('assert_eq!(mode,"tensor");','assert!(matches!(mode,"cpu"|"packed"|"tensor"));'));
cp.execFileSync('cargo',['build','--release','--locked','--offline','--features','host','--example','workload'],{
 cwd:dir,stdio:'inherit',env:{...process.env,CARGO_TARGET_DIR:root+'/target',RUSTFLAGS:'-C target-cpu=native'}});
fs.copyFileSync(root+'/target/release/examples/workload.exe',root+'/bench.exe',fs.constants.COPYFILE_EXCL);
