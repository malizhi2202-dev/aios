const fs=require('fs'),{spawnSync}=require('child_process'),assert=require('node:assert/strict');
const {models,encode}=require('../../../../../tools/cpu-tiles/prompt.cjs');
const dir=__dirname;
const input=encode('docs/benchmark/inference-sets/0054-gguf54.tsv');
fs.writeFileSync(dir+'/ids.tsv',input,{flag:'wx'});
const rows=input.trim().split('\n');
const exe='output/resident54/release/examples/guide.exe';
for(const size of ['06','4']){
 for(const pre of (size==='06'?[0,1]:[1,0])){
   const tag=size+'-'+pre;
   const args=['resident',models[size==='4'?0:1],16,8];
   if(size==='4')args.push(models[1]);
   const lines=[];
   for(const w of [1,2,4,8]){
     for(let pass=0;pass<3;pass++){
       for(let i=0;i<32;i+=w)lines.push(rows.slice(i,i+w).join('|'));
       lines.push('');
     }
   }
   const fd=fs.openSync(dir+'/'+tag+'.txt','wx');
   const r=spawnSync(exe,args,{env:{...process.env,AIOS_CPU_TILE_MODE:'matrix',AIOS_GGUF_PRELOAD:String(pre)},input:lines.join('\n')+'\n',stdio:['pipe',fd,fd]});
   fs.closeSync(fd);
   console.log(tag,r.status);
   assert.equal(r.status,0);
 }
}
