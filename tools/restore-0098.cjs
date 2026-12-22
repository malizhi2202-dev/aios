// Restore the tested 0098 runtime in a clean worktree. No weights are extracted or modified.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto'),{execFileSync}=require('node:child_process');
const root=path.resolve(__dirname,'..');
process.chdir(root);
const evidence='docs/benchmark/records/lab-restore-0098-active';
const archive=evidence+'/release/0098-win-x64.tar.gz';
const source=require('../docs/benchmark/records/lab-q8-restore-0097-0098/recovered.json')['0098'];
const report=require('../docs/benchmark/records/lab-restore-0098-active/verified.json');
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const read=file=>fs.readFileSync(file);
const run=(...args)=>execFileSync(process.execPath,args,{stdio:'inherit',windowsHide:true});
const tar=(...args)=>execFileSync('tar.exe',args,{maxBuffer:16<<20,windowsHide:true});
const files=[...Object.keys(source.artifacts).map(name=>'release/'+name),...Object.keys(report.shaders)];
assert.equal(hash(read(archive)),'30f7b808d3dc29a067c9655a588f128fe541419dbcb820e0e961b3cf10b9e2ab','Unexpected release archive');
assert.deepEqual(tar('-tf',archive).toString().trim().split(/\r?\n/).sort(),files.sort());
for(const [file,digest] of Object.entries(source.sources))assert.equal(hash(read(file)),digest,file);
for(const file of fs.readdirSync('aios-inference-lab/src',{recursive:true})){
  const key='aios-inference-lab/src/'+file.replaceAll('\\','/');
  if(key.endsWith('.rs'))assert(Object.hasOwn(source.sources,key),'Extra module '+key);
}
const output='output/aios-lab';
for(const dir of ['output',output,output+'/release','output/35-lab-src']){
  if(fs.existsSync(dir))assert(fs.lstatSync(dir).isDirectory(),'Unexpected directory or link '+dir);
}
const pending=[];
for(const name of files){
  const dest=output+'/'+name;
  const bytes=tar('-xOf',archive,name);
  if(name.startsWith('release/'))assert.equal(hash(bytes),source.artifacts[path.basename(name)],name);
  if(fs.existsSync(dest)){
    assert(fs.lstatSync(dest).isFile() && read(dest).equals(bytes),'Existing file differs. Use a clean worktree: '+dest);
  }else pending.push([dest,bytes]);
}
// prepare.cjs reads shared Rust files from the frozen CPU commit, with no build.
if(!fs.existsSync('output/35-lab-src'))run('aios-inference-lab/prepare.cjs');
fs.mkdirSync(output+'/release',{recursive:true});
for(const [dest,bytes] of pending)fs.writeFileSync(dest,bytes,{flag:'wx'});
const audit=JSON.parse(execFileSync(process.execPath,[evidence+'/verify.cjs'],{encoding:'utf8',windowsHide:true}));
assert.deepEqual(audit,report);
run('tools/qwen4-history.cjs','0098','--workspace','--check');
console.log('0098 mix verified. Restored '+pending.length+' files. Model weights remain local.');
