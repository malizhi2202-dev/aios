// Retrospective proxy. Leave out the entire source answer when selecting peers.
// Uses the 0001-0010 bank only. Shared normalization means this is not a blind test.
const fs=require('node:fs'),assert=require('node:assert/strict');
const d='docs/benchmark/inference-sets/records/';
const h=fs.readFileSync(d+'0013-hidden-heads/heads.bin');
const tails=fs.readFileSync(d+'0015-hidden-backends/tails.bin');
const keys=new Uint32Array(h.buffer,h.byteOffset,h.length/4);
const n=keys[1],start=keys.length-42*n;
assert.equal(n*64,tails.length);
const groups=new Map(),ids=[],answer=[],next=[];
for(let i=1;i<=10;i++){
 const f=d+'0013-hidden-heads/'+String(i).padStart(4,'0')+'.txt';
 const lines=fs.readFileSync(f,'utf8').split(/\r?\n/).filter(l=>l.startsWith('ROW\t')).slice(0,32);
 assert.equal(lines.length,32);
 for(const [j,line] of lines.entries()){
  const row=JSON.parse(line.split('\t')[12]);
  for(let k=0;k+2<row.length;k++){
   const id=ids.length,t=row[k];
   assert.equal(t,tails.readUInt32LE(64*id));
   assert.equal(row[k+1],keys[start+42*id]);
   ids.push(t);answer.push(i*32+j);next.push(row[k+1]);
   if(!groups.has(t))groups.set(t,[]);
   groups.get(t).push(id);
  }
 }
}
assert.equal(ids.length,n);
function pop(x){
 x-=(x>>>1)&0x55555555;
 x=(x&0x33333333)+((x>>>2)&0x33333333);
 return Math.imul((x+(x>>>4))&0x0f0f0f0f,0x01010101)>>>24;
}
const data={};
function record(label,ok){const r=data[label]??={n:0,correct:0};r.n++;r.correct+=+ok}
for(let i=0;i<n;i++){
 const best=[];
 for(const j of groups.get(ids[i])){
  if(answer[i]===answer[j])continue;
  let d=0;
  for(let l=0;l<40;l++)d+=pop(keys[start+42*i+2+l]^keys[start+42*j+2+l]);
  if(best.length===5&&best[4].d<=d)continue;
  best.push({d,t:next[j]});best.sort((a,b)=>a.d-b.d);if(best.length>5)best.pop();
 }
 if(!best.length){record('no_peer',false);continue}
 const hits=1280-best[0].d,ok=best[0].t===next[i];
 if(hits>=948){record('existing',ok);continue}
 record('below',ok);
 const band=hits>=896?'896-947':hits>=832?'832-895':hits>=768?'768-831':'below768';
 record(band+' nearest',ok);
 const peers=best.filter(r=>r.d<=best[0].d+48);
 const same=peers.filter(r=>r.t===best[0].t);
 if(same.length>=2)record(band+' corroborated',ok);
 if(same.length>=2&&same.length*2>peers.length)record(band+' majority',ok);
}
console.table(Object.fromEntries(Object.entries(data).map(([k,r])=>[k,{...r,percent:+(r.correct*100/r.n).toFixed(1)}])));
