// Retrospective proxy. Leave out the entire source answer when selecting peers.
// Uses the 0001-0010 bank only. Shared normalization means this is not a blind test.
const fs=require('node:fs'),assert=require('node:assert/strict');
const d='docs/benchmark/inference-sets/records/';
const h=fs.readFileSync(d+'0013-hidden-heads/heads.bin');
const tails=fs.readFileSync(d+'0015-hidden-backends/tails.bin');
const keys=new Uint32Array(h.buffer,h.byteOffset,h.length/4);
const n=keys[1],start=keys.length-42*n;
assert.equal(n*64,tails.length);
const groups=new Map(),ids=[],answer=[],next=[],left=[];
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
   left.push(row.length-1-k);ids.push(t);answer.push(i*32+j);next.push(row[k+1]);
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

const root=process.argv[2]||'output/cpu-chain';
const series=fs.readFileSync(root+'/width.tsv','utf8').trim().split(/\r?\n/).slice(1).map(l=>l.split('\t'));
const width=[0];
for(let w=1;w<=8;w++){
 const sorted=series.filter(r=>+r[2]===w).flatMap(r=>JSON.parse(r[3])).sort((a,b)=>a-b);
 assert(sorted.length>=10);
 width.push(Math.round((sorted[sorted.length/2]+sorted[sorted.length/2-1])/2));
}
const bands=[0,768,832,896,928,948,973,999,1024,1088,1152];
const records=[], counts=bands.flatMap(()=>[[],[]]);
const prefix=(i,j,max)=>{
 let k=0;
 while(k<max&&tails.readUInt32LE(64*i+4*(k+1))===tails.readUInt32LE(64*j+4*(k+1)))k++;
 return k;
};
for(let i=0;i<n;i++){
 const best=[];
 for(const j of groups.get(ids[i])){
  if(answer[i]===answer[j])continue;
  let d=0;
  for(let l=0;l<40;l++)d+=pop(keys[start+42*i+2+l]^keys[start+42*j+2+l]);
  if(best.length===5&&best[4].d<=d)continue;
  best.push({d,j});best.sort((a,b)=>a.d-b.d);if(best.length>5)best.pop();
 }
 if(!best.length){records.push({matched:0,old:0});continue}
 const {d,j}=best[0],same=1280-d;
 const support=best.slice(1).some(p=>p.d<=d+48&&next[j]===next[p.j]);
 const group=bands.findLastIndex(b=>same>=b)*2+(+support);
 const max=Math.min(7,left[i]-1,left[j]);
 const matched=prefix(i,j,max);
 const old=same>=1024?7:same>=999?3:same>=973?2:same>=948?1:0;
 records.push({matched,old,group,max});counts[group].push(i);
}
// Proxy cost from each current accepted token to the end of the same answer.
// A forward commits its verified prefix plus the model's next token.
function future(i,skip){
 if(skip>=left[i])return 0;
 if(skip+1===left[i])return 1;
 assert.equal(answer[i],answer[i+skip]);
 return records[i+skip].calls;
}
for(let i=n-1;i>=0;i--){
 const r=records[i];
 r.calls=1+future(i,1+Math.min(r.old,r.matched));
}
const stats=counts.map((idx,g)=>{
 const saved=Array(8).fill(0),match=Array(8).fill(0),num=Array(8).fill(0);
 for(const i of idx){
  const r=records[i];
  for(let k=1;k<=r.max;k++){
   const yes=Math.min(r.matched,k);
   num[k]++;match[k]+=+(yes>=k);saved[k]+=future(i,1)-future(i,1+yes);
  }
 }
 return {minBits:bands[g>>1],support:g%2,n:idx.length,num,match,saved};
});
// Shrink low-count bins toward pooled evidence at the same similarity.
const values=stats.map((s,g)=>s.saved.map((total,k)=>{
 const o=stats[g^1],pooled=(total+o.saved[k])/(s.num[k]+o.num[k]+12);
 return Math.round(1000*(total+pooled*40)/(s.num[k]+40));
}));
const result={width,bands,stats,values};
console.log(width);
for(const [i,s] of stats.entries())console.log(s.minBits,s.support,s.n,values[i].slice(1).join(' '));
fs.writeFileSync(root+'/fit.json',JSON.stringify(result,null,2)+'\n',{flag:'wx'});
fs.writeFileSync(root+'/bench-src/src/cost_table.rs',[
 'const WIDTH_US: [i32;9] = '+JSON.stringify(width)+';',
 'const BANDS: [usize;'+bands.length+'] = '+JSON.stringify(bands)+';',
 'const VALUE: [[i32;8];'+values.length+'] = '+JSON.stringify(values)+';'
].join('\n')+'\n',{flag:'wx'});
