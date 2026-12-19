const fs=require('fs'),{spawnSync}=require('child_process'),assert=require('node:assert/strict');
const {models,encode}=require('../../../../../tools/cpu-tiles/prompt.cjs');
const dir=__dirname;
const input=encode('docs/benchmark/inference-sets/0055-fresh55.tsv');
fs.writeFileSync(dir+'/ids.tsv',input,{flag:'wx'});
const rows=input.trim().split('\n');
const warm=fs.readFileSync(dir+'/../0054-gguf-resident/ids.tsv','utf8').trim().split('\n').slice(0,4);
for(const size of ['4','06']){
 const args=['resident',models[size==='4'?0:1],16,8];
 if(size==='4')args.push(models[1]);
 const lines=[...warm,'',...rows,''];
 for(let i=0;i<32;i+=8)lines.push(rows.slice(i,i+8).join('|'));
 const path=dir+'/'+size+'.txt';
 const fd=fs.openSync(path,'wx');
 const r=spawnSync('output/resident54/release/examples/guide.exe',args,{env:{...process.env,AIOS_CPU_TILE_MODE:'matrix',AIOS_GGUF_PRELOAD:'1'},input:lines.join('\n')+'\n\n',stdio:['pipe',fd,fd]});
 fs.closeSync(fd);assert.equal(r.status,0);
 const results=[...fs.readFileSync(path,'utf8').matchAll(/^result mode=(\w+) seconds=([\d.]+) ids=(\[.*\])/gm)];
 assert.equal(results.length,40);
 const a=results.slice(4,36);
 assert.deepEqual(a.flatMap(m=>JSON.parse(m[3])),results.slice(36).flatMap(m=>JSON.parse(m[3])));
 console.log(size,512/a.reduce((v,m)=>v+Number(m[2]),0));
}

