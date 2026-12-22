// Inspect the pinned GSQ-RCO first shard without reading tensor payloads.
'use strict';
const fs=require('node:fs'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const url='https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/38e9fe264223145a2c0b52e77d569da0a1161e9f/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf';
const size=15537914144, hash='6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033';
const file='models/gsq-iq3-01.gguf.part';
function header(file) {
 const fd=fs.openSync(file,'r'),buf=Buffer.alloc(16<<20);
 let n;
 try {n=fs.readSync(fd,buf)} finally {fs.closeSync(fd)}
 let p=0;
 function take(k){assert(Number.isSafeInteger(k)&&k>=0&&p+k<=n,'bad or incomplete GGUF header');p+=k;return p-k}
 const u32=()=>buf.readUInt32LE(take(4)),u64=()=>Number(buf.readBigUInt64LE(take(8)));
 function str(){let k=u64();return buf.toString('utf8',take(k),p)}
 function skip(t,depth=0){
  assert(depth<3);
  if(t===8)take(u64());
  else if(t===9){let type=u32(),count=u64();assert(count<=n);for(let i=0;i<count;i++)skip(type,depth+1)}
  else take([1,1,2,2,4,4,4,1,0,0,8,8,8][t]);
 }
 assert.equal(u32(),0x46554747);assert.equal(u32(),3);
 const count=u64(),keys=u64(),tensors=[];
 assert(count<=10000&&keys<=10000);
 let align=32;
 for(let i=0;i<keys;i++){
  const key=str(),type=u32();
  if(key==='general.alignment'){assert.equal(type,4);align=u32()}else skip(type);
 }
 assert.equal(align,32);
 for(let i=0;i<count;i++){
  const name=str(),dims=u32();assert(dims>0&&dims<=4);
  tensors.push({name,shape:Array.from({length:dims},u64),type:u32(),offset:u64()});
 }
 const base=Math.ceil(p/align)*align;
 for(const t of tensors)t.offset+=base;
 return tensors.sort((a,b)=>a.offset-b.offset);
}
const bytes=256*512*2048/256*98;
const offsets={down:13961413408,gate:14065287968,up:14171267872};
const digest=b=>crypto.createHash('sha256').update(b).digest('hex');
function inspect(){
 const tensors=header(file);
 assert.equal(tensors.length,911);
 const routed=tensors.filter(t=>/^blk\.\d+\.ffn_(gate|down|up)_exps\.weight$/.test(t.name)&&Number(t.name.split('.')[1])<40);
 assert.equal(routed.length,120);
 console.log({url,size,hash,types:Object.entries(Object.groupBy(routed,t=>t.type)).map(([t,a])=>[t,a.length])});
 for(const [name,offset] of Object.entries(offsets)){
  const t=routed.find(t=>t.name==='blk.37.ffn_'+name+'_exps.weight');
  assert.equal(t.type,18);assert.equal(t.offset,offset);
  assert.deepEqual(t.shape,name==='down'?[512,2048,256]:[2048,512,256]);
  assert.equal(tensors[tensors.indexOf(t)+1].offset-offset,bytes);
  console.log(name,'bytes='+offset+'-'+(offset+bytes-1));
 }
}
function verify(){
 const manifest=require('./iq3-37.json');
 for(const name of Object.keys(offsets)){
  const path='models/gsq-37-'+name+'.bin';
  assert.equal(fs.statSync(path).size,bytes);
  const actual=digest(fs.readFileSync(path));
  assert.equal(actual,manifest[name],path);
  const sidecar=path.replace(/\.bin$/,'.sha256');
  if(fs.existsSync(sidecar))assert.equal(fs.readFileSync(sidecar,'utf8').trim(),actual);
  else fs.writeFileSync(sidecar,actual+'\n',{flag:'wx'});
  console.log(path,actual);
 }
}
if(require.main===module){
 if(process.argv[2]==='fetch'){
  const {execFileSync}=require('node:child_process');
  for(const [name,start] of Object.entries(offsets)){
   const path='models/gsq-37-'+name+'.bin';
   let done=fs.existsSync(path)?fs.statSync(path).size:0;
   assert(done<=bytes);
   while(done<bytes){
    const count=Math.min(8<<20,bytes-done);
    const args=['-fsSL','--max-time','240','--max-filesize',String(count),
     '--range',(start+done)+'-'+(start+done+count-1),url];
    const data=execFileSync('curl.exe',args,{maxBuffer:count+1024,windowsHide:true});
    assert.equal(data.length,count);
    assert.equal(fs.existsSync(path)?fs.statSync(path).size:0,done);
    fs.appendFileSync(path,data);
    done+=count;
   }
  }
  verify();
 }else if(process.argv[2]==='verify')verify();
 else inspect();
}
module.exports={file,url,size,hash,header,offsets,bytes,digest};

