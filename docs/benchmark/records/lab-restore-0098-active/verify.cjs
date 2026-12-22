'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto'),{spawnSync,execFileSync}=require('node:child_process');
process.chdir(path.resolve(__dirname,'../../../..'));
const snap=require('../lab-q8-restore-0097-0098/recovered.json')['0098'];
const hash=data=>createHash('sha256').update(data).digest('hex');
const read=f=>fs.readFileSync(f);
const text=f=>read(f).toString('utf8');
const tree='output/35-lab-src/src/',release='output/aios-lab/release/';
// Check the shared modules at the immutable CPU revision even without old Lab backups.
const base='dc990507d0295199b2dd830111246038c8ab6856';
const manifest='docs/benchmark/inference-sets/records/0098-q8-layout/freeze.sha256';
const files=text(manifest).trim().split(/\r?\n/);
const report={version:'0098',sourceFiles:0,localModules:0,sharedModules:0,original:{},rebuild:{},shaders:{}};
for(const entry of files){
  const [digest,file]=entry.split(/\s+/);
  if(file.includes('\\output\\'))report.original[path.basename(file)]=digest.toLowerCase();
  else{assert.equal(hash(read(file)),digest.toLowerCase(),file);report.sourceFiles++;}
}
assert.equal(report.sourceFiles,33);
for(const [file,digest] of Object.entries(snap.sources))assert.equal(hash(read(file)),digest,file);
assert(!fs.existsSync(tree+'host/qwen4/waves/tail.rs'));
assert(!fs.existsSync(tree+'host/qwen4/weights/ple_read.rs'));
for(const relative of fs.readdirSync(tree,{recursive:true}).filter(f=>f.endsWith('.rs'))){
  const key='aios-inference-lab/src/'+relative.replaceAll('\\','/');
  const bytes=read(tree+relative);
  if(snap.sources[key]){
    assert.equal(hash(bytes),snap.sources[key],key);report.localModules++;
  }else{
    const source=key.replace('aios-inference-lab/','aios-inference/');
    const raw=execFileSync('git',['cat-file','blob',base+':'+source],{maxBuffer:16<<20,windowsHide:true});
    assert(raw.equals(bytes),source);report.sharedModules++;
  }
}
assert.equal(report.localModules,26);assert.equal(report.sharedModules,36);
for(const [file,expected] of Object.entries(snap.artifacts)){
  report.rebuild[file]=hash(read(release+file));
  assert.equal(report.rebuild[file],expected,file);
}
const dll=read(release+'aios_dx12.dll');
for(const [,h] of text('tools/Build-Qwen4Dx.cmd').matchAll(/-Fh "%OUT%\\([\w]+\.h)"/g)){
  const blob=Buffer.from([...text('output/aios-lab/'+h).split('[] = {').at(-1).matchAll(/0x([a-f0-9]{2})/gi)].map(m=>parseInt(m[1],16)));
  assert.equal(blob.subarray(0,4).toString(),'DXBC');
  assert(dll.includes(blob),h);report.shaders[h]=hash(blob);
}
assert.equal(Object.keys(report.shaders).length,5);
const launch=(...args)=>spawnSync(process.execPath,['tools/qwen4-history.cjs',...args],{encoding:'utf8'});
assert.equal(launch('0098','--workspace','--check').status,0);
assert.notEqual(launch('0097','--workspace','--check').status,0);
assert.match(launch('0098','--workspace','--build').stderr,/only supported for isolated snapshots/);
console.log(JSON.stringify(report,null,2));
