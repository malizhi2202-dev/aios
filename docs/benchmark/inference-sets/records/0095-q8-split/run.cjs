const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync,spawn}=require('node:child_process');
const {digest}=require('../../../../../aios-inference-lab/iq3.cjs');
const root='docs/benchmark/inference-sets/',exe='output/aios-lab/release/aios-lab.exe';
const cfg=JSON.parse(fs.readFileSync(root+'records/0093-q8-experts/base1.txt','utf8').split('\n')[0]);
function run(tag) {
 const [,mode]=tag.match(/^(base|fuse|auto|wide|fixed|live|guard|verify)\d+$/)||[];
 assert(mode,tag);
 const dir=__dirname+'/',wide=['wide','fixed','live'].includes(mode),guard=['guard','verify'].includes(mode);
 const set=root+(guard?'records/0068-q8-cold/quick.tsv':wide?'records/0095-q8-split/short.tsv':'0095-split.tsv');
 const split=['guard','fuse','fixed'].includes(mode)?'1':['auto','verify','live'].includes(mode)?'auto':'0';
 const opts={...cfg.opts,AIOS_CPU_WAVE:wide?'8':'1',AIOS_Q4_THREADS:wide?'12':'10',
   AIOS_LAB_COLD_FUSE:wide?'decode':'0',AIOS_LAB_Q8_Z_SPLIT:split,AIOS_DX_VERIFY:guard?'1':'0'};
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
 assert.equal(get('done').length,guard?4:wide?32:34);
 assert.equal(get('wave').length,guard||wide?4:34);
 assert.match(get('hot_k')[0],/^hot_k=39 /);
 assert.match(get('dense_calls')[0],/overlap=true/);
 const z=get('z_auto');
 assert.equal(z.length,split==='0'?0:1);
 if(z.length){
  assert(z[0].startsWith('z_auto='+(split==='auto')+' '));
  assert.match(z[0],/ split=[1-9]/);
  assert.match(z[0],split==='1'?/ cpu=0 /:/ cpu=[1-9]/);
  assert.match(z[0],guard?/ z_checked=[1-9]/:/ z_checked=0$/);
 }
 if(guard){
  const old=fs.readFileSync(root+'records/0093-q8-experts/guard1.txt','utf8').split(/\r?\n/);
  const signature=l=>l.split(' ttft=')[0]+' '+l.split(' tokens=')[1];
  assert.deepEqual(get('request'),old.filter(l=>l.startsWith('request=')));
  assert.deepEqual(get('done').map(signature),old.filter(l=>l.startsWith('done=')).map(signature));
 }
 if(wide)assert.match(get('cold_jobs')[0],/^cold_jobs=[1-9]/);
 console.log(z[0]||'original');
}
for(const tag of process.argv.slice(2))run(tag);
