'use strict';
// Reproducible prompt shuffle. The seed and the first schedule are archived
// before measuring. Never reseed a failing round to select a better result.
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path');
const {randomBytes,createHash}=require('node:crypto');
const norm=s=>s.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]/gu,'');
const minimum=known=>Math.max(1,Math.ceil(known/4));
function shuffle(input,seed){
 const a=input.slice();
 for(let i=a.length-1;i>0;i--){
  seed=(Math.imul(seed,1664525)+1013904223)>>>0;
  const j=Math.floor((i+1)*seed/4294967296);
  [a[i],a[j]]=[a[j],a[i]];
 }
 return a;
}
function plan(known,fresh,seen,seed){
 assert(Number.isInteger(seed)&&seed>=0&&seed<=0xffffffff);
 assert(known.length&&fresh.length>=minimum(known.length),'new prompts must be at least 20% of total');
 const prior=new Set([...seen,...known.map(x=>x.prompt)].map(norm));
 for(const p of fresh){
  const key=norm(p.prompt);assert(key&&!prior.has(key),'duplicate prompt '+p.prompt);
  assert(p.expect?.trim(),'missing expected result');prior.add(key);
 }
 const rows=[...known,...fresh].map((q,id)=>({...q,id,fresh:id>=known.length}));
 const order=shuffle(rows,seed),starts=shuffle(rows.map((_,i)=>i%2?'BA':'AB'),seed^0x9e3779b9);
 return {version:1,seed,known:known.length,fresh:fresh.length,order:order.map((r,i)=>({...r,order:starts[i]}))};
}
function archive(dir,known,fresh,hashes,seed){
 const root=path.resolve(dir,'../..'),file=path.join(dir,'round.json');
 const original=fs.existsSync(file)?JSON.parse(fs.readFileSync(file,'utf8')):null;
 const draw=original?.seed??seed??randomBytes(4).readUInt32LE();
 const read=f=>fs.readFileSync(f,'utf8').split(/\r?\n/).filter(l=>l&&!l.startsWith('#')).map(l=>l.split('\t')[6]||'');
 const seen=original?[]:fs.readdirSync(root).filter(f=>f.endsWith('.tsv')).flatMap(f=>read(path.join(root,f)));
 if(!original)for(const d of fs.readdirSync(path.dirname(dir))){
  const p=path.resolve(dir,'..',d,'round.json');
  if(fs.existsSync(p))for(const q of JSON.parse(fs.readFileSync(p,'utf8')).order)seen.push(q.prompt);
  const t=path.resolve(dir,'..',d,'fresh.tsv');
  if(fs.existsSync(t))seen.push(...read(t));
 }
 const result={...plan(known,fresh,seen,draw),hashes};
 result.sha256=createHash('sha256').update(JSON.stringify(result)).digest('hex');
 if(original)assert.deepEqual(result,original,'frozen round changed');
 else fs.writeFileSync(file,JSON.stringify(result,null,1)+'\n',{flag:'wx'});
 return result;
}
// Validate a stored schedule offline, without the model or the original GPU.
function verifyRound(record){
 const {version,seed,order,hashes,sha256}=record;
 assert.equal(version,1);
 assert(Array.isArray(order)&&order.length>0);
 assert(hashes&&Object.keys(hashes).length>0,'missing build hashes');
 const sorted=order.slice().sort((a,b)=>a.id-b.id);
 const clean=sorted.map(({id,order,fresh,...row},i)=>{
  assert.equal(id,i,'missing prompt ID');
  assert(row.prompt?.trim(),'missing prompt');
  return row;
 });
 const candidate={...plan(clean.slice(0,record.known),clean.slice(record.known),[],seed),hashes};
 const digest=createHash('sha256').update(JSON.stringify(candidate)).digest('hex');
 assert.equal(sha256,digest,'round digest changed');
 assert.deepEqual(record,{...candidate,sha256},'invalid question or A/B order');
}
module.exports={minimum,shuffle,plan,archive,verifyRound};
