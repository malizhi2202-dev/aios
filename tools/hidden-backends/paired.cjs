// Preserve the frozen dispatch and predictor. Only switch the existing gate
// between whole requests/batches, never while a service has live requests.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve('output',process.argv[2]||'hidden-backends-v1'),dir=root+'/paired-src';
assert.equal(path.dirname(root),path.resolve('output'));
fs.cpSync(root+'/bench-src',dir,{recursive:true,force:false,errorOnExist:true});
const file=dir+'/src/look.rs',work=dir+'/examples/workload.rs';
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n');
const toggle='pub(crate) fn enabled() -> bool {';
assert(read(file).includes(toggle));
fs.writeFileSync(file,read(file).replace(toggle,[
 'use std::sync::atomic::{AtomicBool,Ordering};',
 'static ARM: AtomicBool=AtomicBool::new(false);',
 'pub fn switch(on:bool){ARM.store(on,Ordering::Relaxed)}',
 toggle,'    if !ARM.load(Ordering::Relaxed){return false;}'].join('\n')));
let w=read(work).replace('server_state, tensor_state','server_state')
 .replace("mut s: Service<'_, N>,","mut services: [Service<'_, N>;2],")
 .replace('            let start_counts=',[
  '            let first=if round==0{batch%2}else{(batch.saturating_sub(1)/4)%2};',
  '            for arm in [first,1-first] {',
  '            let s=&mut services[arm];',
  '            let group=group.clone();',
  '            aios_inference::look::switch(arm==1);',
  '            logs.push(format!("ARM {arm} {round} {batch}"));',
  '            let start_counts='].join('\n'))
 .replace('        println!("{}", logs.join','        }\n        println!("{}", logs.join')
 .replace(/    let rounds = args\.get[\s\S]*?    rt\.report\(\);/,[
  '    assert_eq!(mode,"cpu");',
  '    for round in 0..2 {',
  '        let mut a=server_state();let mut b=server_state();',
  '        let s=[Service::new(&mut a,model.bytes()),Service::new(&mut b,model.bytes())];',
  '        measure(&mut rt,s,&rows,round);',
  '    }','    rt.report();'].join('\n'));
assert(w.includes('for arm in')&&w.includes('let mut a=server_state()'));
fs.writeFileSync(dir+'/examples/paired.rs',w);
