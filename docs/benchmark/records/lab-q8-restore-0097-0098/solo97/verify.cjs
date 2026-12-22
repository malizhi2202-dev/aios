// Audit both the active Lab build and the pre-restore backup.
'use strict';
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {execFileSync}=require('node:child_process'),{createHash}=require('node:crypto');
const sha=data=>createHash('sha256').update(data).digest('hex');
const file=f=>sha(fs.readFileSync(f));
const snapshot=require('../recovered.json')['0097'],before=require('./before.json');
const base='dc990507d0295199b2dd830111246038c8ab6856';
const q='aios-inference-lab/';
process.chdir(path.resolve(__dirname,'../../../../..'));
for(const [f,h] of Object.entries(snapshot.sources))assert.equal(file(f),h,f);
const generated='output/35-lab-src/';
const rust=fs.readdirSync(generated+'src',{recursive:true}).filter(f=>f.endsWith('.rs')).map(f=>'src/'+f.replaceAll('\\','/'));
let overlay=0,shared=0;
for(const f of rust){
  const data=fs.readFileSync(generated+f);
  if(snapshot.sources[q+f]){
    assert.equal(sha(data),snapshot.sources[q+f]);overlay++;
  }else{
    assert(data.equals(execFileSync('git',['show',base+':aios-inference/'+f])),f);shared++;
  }
}
assert.equal(overlay,26);assert.equal(shared,36);
assert(!fs.existsSync(q+'src/host/qwen4/waves/tail.rs'));
const archive=__dirname+'/pre-restore-0101.tar.gz';
const order=execFileSync('tar.exe',['-tf',archive]).toString().trim().split(/\r?\n/);
assert.equal(order.length,11);
const source=Buffer.concat(order.map(f=>{
  const data=fs.readFileSync('output/aios-lab-previous-0101/source/'+f);
  assert.equal(sha(data),before[f].toLowerCase());return data;
}));
assert(execFileSync('tar.exe',['-xOf',archive],{maxBuffer:4<<20}).equals(source));
assert.equal(file(archive),before[path.relative('.',archive).replaceAll('\\','/')].toLowerCase());
const bins={};
for(const name of Object.keys(snapshot.artifacts)){
  const f='output/aios-lab/release/'+name;
  assert.equal(file('output/aios-lab-previous-0101/aios-lab/release/'+name),before[f].toLowerCase());
  bins[name]=file(f);
}
const folder='output/aios-lab/release/';
const flags=fs.readdirSync(folder,{recursive:true}).filter(f=>f.endsWith('bin-aios-lab.json'));
assert.equal(flags.length,1);
const {features,rustflags}=JSON.parse(fs.readFileSync(folder+flags[0]));
assert.deepEqual(rustflags,['-C','target-cpu=native']);
const dll=fs.readFileSync(folder+'aios_dx12.dll');
const shader={};
for(const name of ['head6','head8','draft8','stripe']){
  const code=fs.readFileSync('output/aios-lab/'+name+'.h','utf8').split('[] = {').at(-1);
  const blob=Buffer.from([...code.matchAll(/0x([a-f0-9]{2})/gi)].map(m=>parseInt(m[1],16)));
  assert.equal(blob.subarray(0,4).toString(),'DXBC');
  assert(dll.includes(blob));
  shader[name]=sha(blob);
}
assert(!fs.existsSync('output/aios-lab/compact8.h'));
console.log(JSON.stringify({base,restored:Object.keys(snapshot.sources).length,overlay,shared,backup:order.length,
  features:JSON.parse(features),rustflags,bins,shader},null,2));
