const fs=require('node:fs'),assert=require('node:assert/strict');
const {files,tokenizer}=require('../../../../../aios-inference-lab/ask.cjs');
const dir=__dirname+'/',bank=dir+'../../';
const read=p=>fs.readFileSync(p,'utf8').trimEnd().split(/\r?\n/);
const lines=read(bank+'0083-ggufdx83.tsv').slice(1).map(l=>l.split('\t'));
assert.equal(lines.length,32);
const warm=read(bank+'records/0054-gguf-resident/ids.tsv')[0];
const ids=Array.from(files.values(),file=>{
  const t=tokenizer('models/'+file);
  return lines.map((a,i)=>{assert.equal(+a[1],i);return t.prompt(a[6]).join(' ')});
});
assert.deepEqual(ids[0],ids[1]);
const long=lines.filter(a=>a[4]==='long').map(a=>+a[1]);
assert.equal(long.length,8);
const short=[warm,...ids[0]];
for(const n of [2,4,8])for(let i=0;i<32;i+=n)short.push(ids[0].slice(i,i+n).join('|'));
const lengths=ids[0].map(s=>s.split(' ').length);
for(const [name,arr] of [['short',short],['long',[warm,...long.map(i=>ids[0][i])]]]){
 const str=arr.join('\n')+'\n',p=dir+name+'.ids';
 if(process.argv.includes('--check'))assert.equal(fs.readFileSync(p,'utf8').replace(/\r\n/g,'\n'),str);
 else fs.writeFileSync(p,str,{flag:'wx'});
}
console.log({long,lengths});
