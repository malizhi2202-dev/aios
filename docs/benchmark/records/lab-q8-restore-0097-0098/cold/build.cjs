// Materialize a separate, instrumented copy of the immutable 0098 package.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {execFileSync,spawnSync}=require('node:child_process');
const {createHash}=require('node:crypto');
const root=path.resolve(__dirname,'../../../../..');
process.chdir(root);
const snap=require('../recovered.json')['0098'];
const hash=data=>createHash('sha256').update(data).digest('hex');
const dir=path.join(root,'output/aios-lab-q8-cold-audit');
const files={};
for(const [f,digest] of Object.entries(snap.sources)){
  const data=fs.readFileSync('output/aios-lab-recovered/0098/'+f);
  assert.equal(hash(data),digest,f);files[f]=data;
}
function edit(name,replacements) {
  const f='aios-inference-lab/src/host/qwen4/'+name;
  let code=files[f].toString().replaceAll('\r\n','\n');
  for(const [from,to] of replacements){
    assert.equal(code.split(from).length,2,from);
    code=code.replace(from,()=>to);
  }
  files[f]=Buffer.from(code);
}
edit('expert.rs',[
  ['struct Job {',fs.readFileSync(__dirname+'/trace.rs','utf8')+'\nstruct Job {'],
  ['FnOnce(Buffer) + Send','FnOnce(Buffer, Instant, Instant) + Send'],
  ['Receiver<(Buffer, f64, Instant)>','Receiver<(Buffer, f64, Instant, Instant)>'],
  ['after(job.buf);','after(job.buf, start, Instant::now());'],
  ['* 1000., end))','* 1000., start, end))'],
  ['Receiver<(Expert, R, f64)>','Receiver<(Expert, R, f64, (Stamp, bool))>'],
  ['move |gate| {','move |gate, ga, gb| {'],
  ['let Ok(down) = down_rx.recv()','let Ok((down, da, db)) = down_rx.recv()'],
  ['let _ = result.send((expert, values, start.elapsed().as_secs_f64() * 1e3));',
   'let end = Instant::now();\n                    let (a,b) = if gb >= db { (ga,gb) } else { (da,db) };\n                    let _ = result.send((expert, values, (end-start).as_secs_f64() * 1e3, ([a,b,start,end], gb>=db)));'],
  ['move |down| {','move |down, da, db| {'],['down_tx.send(down)','down_tx.send((down, da, db))'],
  ['(Expert, f64, Instant) {','(Expert, f64, (Stamp, bool)) {'],
  ['(gate, t1, gate_end)','(gate, t1, ga, gate_end)'],['(down, t2, down_end)','(down, t2, da, down_end)'],
  ['(e, t1.max(t2), gate_end.max(down_end))',
   'let gate_last = gate_end >= down_end;\n        let (a,b) = if gate_last { (ga,gate_end) } else { (da,down_end) };\n        (e, t1.max(t2), ([a,b,b,b], gate_last))'],
  ['move |b| tx.send((id, b.slice()[0]))','move |b, _, _| tx.send((id, b.slice()[0]))'],
  ['(normal, _, _) = lane.rx','(normal, _, _, _) = lane.rx']
]);
const trace='crate::host::qwen4::expert::trace_wait(phase, chunk.len(), fuse, submission, wait, critical, drained);';
const last='if stamp.0[3] > critical.0[3] { critical = stamp; }';
edit('model/schedule.rs',[
  ['let issued = stats.moe_parts.as_ref().filter(|_| !fuse).map(|_| Instant::now());',
   'let submission = Instant::now();\n            let mut critical = ([submission; 4], false);\n            let issued = stats.moe_parts.as_ref().filter(|_| !fuse).map(|_| submission);'],
  ['let (expert, values, compute_ms) = rx.recv()','let (expert, values, compute_ms, stamp) = rx.recv()'],
  ['readers.cold.compute_ms += compute_ms;',last+'\n                    readers.cold.compute_ms += compute_ms;'],
  ['let joined = wait.elapsed().as_secs_f64() * 1e3;', 'let drained = Instant::now();\n                '+trace+'\n                let joined = (drained-wait).as_secs_f64() * 1e3;'],
  ['let (mut e, read_ms, end) = readers.finish_timed(k, j.id);','let (mut e, read_ms, stamp) = readers.finish_timed(k, j.id);\n                '+last+'\n                let end = stamp.0[3];'],
  ['stats.wait_ms += wait.elapsed().as_secs_f64() * 1000.;','let drained = Instant::now();\n            '+trace+'\n            stats.wait_ms += (drained-wait).as_secs_f64() * 1000.;']
]);
edit('waves/joint.rs',[
  ['println!("reuse_wave=', 'crate::host::qwen4::expert::trace_flush(wave);\n    println!("reuse_wave=']
]);
if(!fs.existsSync(dir))fs.mkdirSync(dir);
for(const [f,data] of Object.entries(files)){
  const dst=path.join(dir,f);
  if(fs.existsSync(dst))assert.equal(hash(fs.readFileSync(dst)),hash(data),f);
  else {fs.mkdirSync(path.dirname(dst),{recursive:true});fs.writeFileSync(dst,data,{flag:'wx'});}
  if(hash(data)!==snap.sources[f])console.log(hash(data),f);
}
const git=execFileSync('git',['rev-parse','--absolute-git-dir'],{encoding:'utf8'}).trim();
const proc=spawnSync('cmd.exe',['/d','/c','tools\\Build-Qwen4Dx.cmd','general'],{
  env:{...process.env,GIT_DIR:git,GIT_WORK_TREE:dir},cwd:dir,stdio:'inherit'
});
if(proc.error)throw proc.error;
process.exitCode=proc.status??1;
