module.exports=({fs,dir,out,patch,anchor})=>{
 fs.copyFileSync(__dirname+'/route.rs',dir+'/src/host/route.rs');
 fs.copyFileSync(__dirname+'/kernel.rs',dir+'/src/host/route_kernel.rs');
 fs.appendFileSync(dir+'/src/host/transposed.rs','\ninclude!("route_kernel.rs");\n');
 patch('src/host/cpu.rs',[['fn dispatch_threads(&self, batch: usize)', 'pub(super) fn dispatch_threads(&self, batch: usize)']]);
 patch('src/host/mod.rs',[
  ['mod transposed;','mod transposed;\npub mod route;'],
  ['let rep = if !self.repack_files.is_empty() {','let rep = if let Some(mat)=route::pack(pool,offset,weights) { mat } else if !self.repack_files.is_empty() {'],
  [anchor,'route::run(self.cpu.as_mut().unwrap(),gate_offset,g,u,act,out);'],
  ['let ids = self.cpu.as_mut().unwrap().run_pick_transposed(act, t);','route::other(t.byte_len());\n                    let ids = self.cpu.as_mut().unwrap().run_pick_transposed(act, t);'],
  ['pool.run_transposed(t, j.act, out);','route::other(t.byte_len());pool.run_transposed(t, j.act, out);'],
  ['self.cpu\n                    .as_mut()\n                    .unwrap()\n                    .run_grouped_transposed(act, mats, &mut dest);','for m in &mats{route::other(m.byte_len())}\n                self.cpu.as_mut().unwrap().run_grouped_transposed(act, mats, &mut dest);']
 ]);
 patch('examples/workload.rs',[
  ['let micros = start.elapsed().as_micros();','let micros = start.elapsed().as_micros();\n            aios_inference::host::route::report(batch);'],
  ['let (model, mut rt) =','assert_eq!(mode,"cpu");aios_inference::host::route::init();\n    let (model, mut rt) =']
 ]);
}
