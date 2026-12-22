// Download GGUF tensor ranges by immutable revision, resuming on chunk boundaries.
'use strict';
const fs=require('node:fs'),assert=require('node:assert/strict');
const {promisify}=require('node:util');
const curl=promisify(require('node:child_process').execFile);
const {url,digest,header,file}=require('./iq3.cjs');
const layout=require('./gsq-layout.json');
const pinned={...require('./gsq-sha256.json'),37:require('./iq3-37.json')};
const block={18:98,21:110};
const chunk=4<<20;
function inspect(){
 const tensors=header(file);
 const supported=[];
 for(const [layer,entries] of Object.entries(layout)){
  for(const [name,[type,off,len]] of Object.entries(entries)){
   const i=tensors.findIndex(t=>t.name==='blk.'+layer+'.ffn_'+name+'_exps.weight');
   const t=tensors[i];
   assert.deepEqual(t.shape,name==='down'?[512,2048,256]:[2048,512,256]);
   assert.deepEqual([type,off,len],[t.type,t.offset,tensors[i+1].offset-off]);
  }
  if(Object.values(entries).every(([type])=>block[type]))supported.push(layer);
 }
 console.log('supported layers',supported.join(','));
}
async function fetchLayers(layers){
 const tasks=[],finish=[];
 for(const layer of layers){
  const entries=layout[layer];
  assert(entries&&Object.values(entries).every(([type])=>block[type]),'unsupported layer '+layer);
  for(const [name,[type,off,len]] of Object.entries(entries)){
   assert.equal(len,block[type]*(1<<20));
   const path='models/gsq-'+layer+'-'+name+'.bin',side=path.replace('.bin','.sha256');
   const chunks=[];
   if(!fs.existsSync(path)){
    for(let i=0;i<len;i+=chunk){
     const n=Math.min(len-i,chunk),part=path+'.'+i+'.part';
     chunks.push(part);
     if(fs.existsSync(part)){assert.equal(fs.statSync(part).size,n);continue}
     tasks.push(async()=>{
      const args=['-fsSL','--max-time','150','--max-filesize',String(n),'--range',(off+i)+'-'+(off+i+n-1),url];
      for(let attempt=1;;attempt++){
       try{
        const {stdout}=await curl('curl.exe',args,{encoding:'buffer',maxBuffer:n+1024,windowsHide:true});
        assert.equal(stdout.length,n);
        fs.writeFileSync(part,stdout,{flag:'wx'});
        break;
       }catch(e){
        console.error(part,attempt,e.code);
        if(attempt>=5)throw e;
        await new Promise(resolve=>setTimeout(resolve,2000*attempt));
       }
      }
     });
    }
   }
   finish.push(()=>{
    const data=chunks.length?Buffer.concat(chunks.map(p=>fs.readFileSync(p))):fs.readFileSync(path);
    assert.equal(data.length,len);
    const sha=digest(data);
    if(pinned[layer])assert.equal(sha,pinned[layer][name],path);
    else console.warn('No previously verified digest for',path,'- audit against BF16 before use');
    if(fs.existsSync(side))assert.equal(fs.readFileSync(side,'utf8').trim(),sha);
    if(chunks.length)fs.writeFileSync(path,data,{flag:'wx'});
    if(!fs.existsSync(side))fs.writeFileSync(side,sha+'\n',{flag:'wx'});
    console.log(path,type,len,sha);
   });
  }
 }
 const total=tasks.length;
 let completed=0;
 await Promise.all(Array.from({length:6},async()=>{
  while(tasks.length){await tasks.shift()();if(++completed%10===0)console.log(completed,total)}
 }));
 for(const f of finish)f();
}
if(require.main===module){
 if(process.argv[2]==='fetch'){
  const ids=process.argv[3].split(',');
  assert(ids.every(s=>/^(?:[0-9]|[123][0-9])$/.test(s))&&new Set(ids).size===ids.length);
  fetchLayers(ids).catch(e=>{console.error(e);process.exitCode=1});
 }else inspect();
}

