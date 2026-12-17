const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path');
const root=path.resolve('output',process.argv[2]||'hidden-heads'),model=fs.readFileSync(root+'/heads.bin');
const n=model.readUInt32LE(4),start=model.length-n*168,buf=Buffer.alloc(8*4*n);
let j=0;
for(let id=1;id<=10;id++){
 const rows=fs.readFileSync(root+'/'+String(id).padStart(4,'0')+'.txt','utf8').split(/\r?\n/).filter(l=>l.startsWith('ROW\t')).slice(0,32);
 assert.equal(rows.length,32);
 for(const line of rows){
  const ids=JSON.parse(line.split('\t')[12]);
  for(let i=0;i+2<ids.length;i++){
   assert.equal(ids[i+1],model.readUInt32LE(start+j*168));
   assert.equal(ids[i+2],model.readUInt32LE(start+j*168+4));
   for(let k=0;k<8;k++)buf.writeUInt32LE(ids[i+k]??0xffffffff,j*32+k*4);
   j++;
  }
 }
}
assert.equal(n,j);fs.writeFileSync(root+'/suffix.bin',buf,{flag:'wx'});
console.log('training rows',n);
