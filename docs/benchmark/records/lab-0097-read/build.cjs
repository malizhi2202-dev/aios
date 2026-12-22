// Materialize a separate, parallel PLE copy of the immutable 0097 package.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {execFileSync,spawnSync}=require('node:child_process');
const {createHash}=require('node:crypto');
const root=path.resolve(__dirname,'../../../..');
process.chdir(root);
const snap=require('../lab-q8-restore-0097-0098/recovered.json')['0097'];
const hash=data=>createHash('sha256').update(data).digest('hex');
const dir=path.join(root,'output/aios-lab-0103');
const files={};
for(const [f,digest] of Object.entries(snap.sources)){
  const data=fs.readFileSync('output/aios-lab-recovered/0097/'+f);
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
files['aios-inference-lab/src/host/qwen4/weights/ple_read.rs']=fs.readFileSync(__dirname+'/ple_read.rs');
edit('model.rs', [['self.w.ngram(ids,','self.w.ngram(self.pool, ids,']]);
edit('weights.rs', [
  ['mod resident;', 'mod resident;\nmod ple_read;'],
  ['fn ngram(&self, history:', 'fn ngram(&self, pool: &mut Pool, history:'],
  ['let mut mixed = ids[0] * m[0] ^ ids[1] * m[1];',
   `let mut mixed = ids[0] * m[0] ^ ids[1] * m[1];
        if ple_read::enabled() && self.hot_tables.is_empty() && q8::weight_format() == q8::WeightFormat::Q8 {
            let rows = std::array::from_fn(|h| {
                let key = if h < 8 { mixed } else { mixed ^ ids[2] * m[2] };
                let mut row = (key.rem_euclid(v[h]) + o[h]) as usize;
                for (file, offset, len) in &self.tables {
                    if row < *len {
                        return (file, *offset + (row * 256) as u64);
                    }
                    row -= len;
                }
                panic!("invalid PLE row");
            });
            return ple_read::gather(pool, rows, timing);
        }`]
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
