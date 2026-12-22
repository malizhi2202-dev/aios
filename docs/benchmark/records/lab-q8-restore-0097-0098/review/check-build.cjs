// Audit live release dependencies, shader blobs and recorded binaries from the repository root.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {execFileSync}=require('node:child_process'),{createHash}=require('node:crypto');
const read=f=>fs.readFileSync(f,'utf8'),sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const snapshot=require('../recovered.json');
const report={versions:{}};
const candidates=execFileSync('rg',['--files','--no-ignore','--hidden','output','-g','aios*lab*.exe','-g','qwen4*lab*.exe','-g','aios*dx12*.dll'],{encoding:'utf8'}).trim().split(/\r?\n/);
const hashes=candidates.map(p=>[p,sha(fs.readFileSync(p))]);
report.candidates=hashes.length;
for(const version of ['0097','0098']){
  const dir='output/aios-lab-recovered/'+version+'/',out=dir+'output/aios-lab/';
  const logs='docs/benchmark/inference-sets/records/'+(version==='0097'?'0097-q8-mtp/cpu8':'0098-q8-layout/mix8');
  const old=JSON.parse(read(logs+'_1.txt').split('\n')[0]).hashes;
  const bin={};
  for(const [file,digest] of Object.entries(snapshot[version].artifacts)){
    const original=old['output/aios-lab/release/'+file];
    const current=sha(fs.readFileSync(out+'release/'+file));
    assert.equal(current,digest);
    assert(original);
    bin[file]={original,current,oldMatches:hashes.filter(([f,h])=>h===original).map(([f])=>f)};
  }
  const release=out+'release/';
  const fingerprints=fs.readdirSync(release,{recursive:true}).filter(f=>f.endsWith('bin-aios-lab.json'));
  assert.equal(fingerprints.length,1);
  const {features,rustflags}=JSON.parse(read(release+fingerprints[0]));
  assert.deepEqual(rustflags,['-C','target-cpu=native']);
  assert.deepEqual(JSON.parse(features),['default','host']);
  const dep=read(release+'aios-lab.d').split('\n')[0].trim();
  const dependencies=new Set(dep.slice(dep.indexOf(': ')+2).split(/ (?=[a-zA-Z]:\\)/).map(f=>path.normalize(f)));
  const tree=dir+'output/35-lab-src/src/';
  const unused=fs.readdirSync(tree,{recursive:true}).filter(f=>f.endsWith('.rs')&&!dependencies.has(path.resolve(tree,f))).map(f=>f.replaceAll('\\','/')).sort();
  assert.deepEqual(unused,['aios-lab.rs','host/qwen4/model/draft_probe.rs','host/qwen4/sparse.rs','main.rs']);
  assert(dependencies.has(path.resolve(dir,'aios-inference-lab/src/aios-lab.rs')));
  assert.equal(dependencies.size,59);
  for(const f of dependencies)assert(fs.existsSync(f),f);
  const dll=fs.readFileSync(release+'aios_dx12.dll');
  const shaders={};
  const command=read(dir+'tools/Build-Qwen4Dx.cmd');
  for(const [,h] of command.matchAll(/-Fh "%OUT%\\([\w]+\.h)"/g)){
    const array=read(out+h).split('[] = {').at(-1);
    const blob=Buffer.from([...array.matchAll(/0x([a-f0-9]{2})/gi)].map(m=>parseInt(m[1],16)));
    const offset=dll.indexOf(blob);
    assert.equal(blob.subarray(0,4).toString(),'DXBC');
    assert(offset>=0,h);
    shaders[h]={bytes:blob.length,offset,sha256:sha(blob)};
  }
  assert.equal(Object.keys(shaders).length,version==='0097'?4:5);
  report.versions[version]={features:JSON.parse(features),rustflags,dependencies:dependencies.size,unused,shaders,bin};
}
console.log(JSON.stringify(report,null,2));
