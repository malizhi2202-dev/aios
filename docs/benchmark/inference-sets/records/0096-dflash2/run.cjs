const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync,spawn}=require('node:child_process');
const {digest}=require('../../../../../aios-inference-lab/iq3.cjs');
const root='docs/benchmark/inference-sets/',exe='output/aios-lab/release/aios-lab.exe';
const cfg=JSON.parse(fs.readFileSync(root+'records/0093-q8-experts/base1.txt','utf8').split('\n')[0]);
function run(tag) {
 const [,mode]=tag.match(/^(base|wide|two|quad)\d+$/)||[];
 assert(mode,tag);
 const dir=__dirname+'/',width=({wide:8,two:2,quad:4})[mode]||1;
 const wide=width>1;
 const set=root+(wide?'records/0096-dflash2/short.tsv':'0096-dflash2.tsv');
 const opts={...cfg.opts,AIOS_CPU_WAVE:String(width),AIOS_Q4_THREADS:width===8?'12':'10',
   AIOS_LAB_COLD_FUSE:width===8?'decode':'0',AIOS_LAB_Q8_Z_SPLIT:'0',AIOS_DX_VERIFY:'0'};
 const files=[set,...Object.keys(cfg.hashes).filter(f=>!f.endsWith('/0093-experts.tsv'))];
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const hashes=Object.fromEntries(files.map(f=>[f,digest(fs.readFileSync(f))]));
 for(const f of files)if(f!==set&&!f.startsWith('output/aios-lab/'))assert.equal(hashes[f],cfg.hashes[f],f);
 const args=[cfg.args[0],'--set='+set,'16','96'];
 const fd=fs.openSync(dir+tag+'.txt','wx');fs.writeSync(fd,JSON.stringify({opts,args,hashes})+'\n');
 const csv=fs.openSync(dir+tag+'.csv','wx');
 const smi=spawn('nvidia-smi.exe',['--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu','--format=csv,noheader,nounits','-lms','500'],{stdio:['ignore',csv,csv],windowsHide:true});
 const t=performance.now();
 const r=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd],windowsHide:true});
 smi.kill();fs.closeSync(csv);
 const end={tag,status:r.status,wall:(performance.now()-t)/1000};
 fs.writeSync(fd,JSON.stringify(end)+'\n');fs.closeSync(fd);
 console.log(end);assert.equal(r.status,0);
 const lines=fs.readFileSync(dir+tag+'.txt','utf8').trim().split(/\r?\n/);
 const get=k=>lines.filter(l=>l.startsWith(k+'='));
 assert.equal(get('done').length,wide?32:34);
 assert.equal(get('wave').length,wide?32/width:34);
 assert.match(get('hot_k')[0],/^hot_k=39 /);
 assert.match(get('dense_calls')[0],/overlap=true/);
 assert.equal(get('dflash2').length,0);
 assert.match(get('waves')[0],/mtp=true/);
 const old=fs.readFileSync(dir+mode+'2.txt','utf8').split(/\r?\n/);
 const signature=l=>l.split(' ttft=')[0]+' '+l.split(' tokens=')[1];
 assert.deepEqual(get('request'),old.filter(l=>l.startsWith('request=')));
 assert.deepEqual(get('done').map(signature),old.filter(l=>l.startsWith('done=')).map(signature));
 if(width===8)assert.match(get('cold_jobs')[0],/^cold_jobs=[1-9]/);

}
for(const tag of process.argv.slice(2))run(tag);
