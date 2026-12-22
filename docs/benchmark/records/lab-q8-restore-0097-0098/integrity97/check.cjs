// Run from the repository root. Read files sequentially. No model, cache or build writes.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const root='models/qwen4-parts/',base='docs/benchmark/inference-sets/records/0097-q8-mtp/';
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const sha=data=>createHash('sha256').update(data).digest('hex');
const reference=JSON.parse(read(base+'cpu1_1.txt')[0]);
const src=JSON.parse(fs.readFileSync(root+'manifest.json','utf8')).Data.Files.filter(f=>f.Type==='blob');
const groups={};
const buf=Buffer.alloc(8*1024*1024);
function check(label,folder,entries){
  const group=groups[label]={count:entries.length,bytes:0,matched:0,problems:[],files:[]};
  for(const {Path:file,Size:size,Sha256:expected} of entries){
    assert(/^(tokenizer-compat\/)?[\w.-]+$/.test(file)&&!file.includes('..')&&/^[a-f0-9]{64}$/i.test(expected),file);
    const f=folder+file;
    if(!fs.existsSync(f)){group.problems.push({file,error:'absent'});continue;}
    const fd=fs.openSync(f,'r'),hash=createHash('sha256');
    let bytes=0;
    try{
      let n;
      while((n=fs.readSync(fd,buf,0,buf.length,null))>0){bytes+=n;hash.update(buf.subarray(0,n));}
    }finally{fs.closeSync(fd)}
    const actual=hash.digest('hex');
    if(actual!==expected.toLowerCase()||(size!==undefined&&size!==bytes)){
      group.problems.push({file,expected,actual,size,bytes});
    }else group.matched++;
    group.files.push({file,bytes,sha256:actual});group.bytes+=bytes;
    if(file.endsWith('.safetensors'))console.error(label,file,actual===expected?'ok':'mismatch');
  }
  console.error(label,group.matched,'/',group.count,group.bytes);
}
assert.equal(src.length,55);
const raw=src.filter(x=>x.Path.endsWith('.safetensors'));
assert.equal(raw.length,33);
check('model',root,raw);
check('aux',root,src.filter(x=>!x.Path.endsWith('.safetensors')));
for(const [name,folder,count] of [['q8','output/qwen4-q8-v1/',716],['mtp','output/qwen4-mtp-q8-v1/',21]]){
  const catalog=folder+'hashes.tsv',digest=sha(fs.readFileSync(catalog));
  const items=read(catalog).map(line=>{const [Sha256,Path]=line.split('\t');return {Path,Sha256};});
  assert.equal(new Set(items.map(i=>i.Path)).size,count);
  check(name,folder,items);
  const g=groups[name];
  g.catalog=digest;g.originalCatalog=reference.hashes[catalog];
  g.complete=Number(read(folder+'complete')[0]);
  g.extra=fs.readdirSync(folder).filter(f=>!['complete','hashes.tsv'].includes(f)&&!items.some(i=>i.Path===f));
  if(g.catalog!==g.originalCatalog||g.bytes!==g.complete||g.extra.length)g.problems.push({error:'catalog, complete or folder mismatch'});
}
const idx=JSON.parse(fs.readFileSync(root+'model.safetensors.index.json')).weight_map;
const ple=Object.entries(idx).filter(([k])=>k.includes('.ngram_embedding.shard_'));
const unique=[...new Set(ple.map(x=>x[1]))].sort();
const pleIds=new Set(ple.map(([k])=>+k.match(/shard_(\d+)\.weight$/)[1]));
assert.equal(pleIds.size,128);for(let i=0;i<128;i++)assert(pleIds.has(i));
for(const name of unique)assert(raw.some(x=>x.Path===name));
const report={manifest:sha(fs.readFileSync(root+'manifest.json')),pleTables:ple.length,pleFiles:unique,groups};
console.log(JSON.stringify(report,null,2));
if(Object.values(groups).some(g=>g.problems.length))process.exitCode=1;
