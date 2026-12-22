const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync,spawn}=require('node:child_process');
const {digest}=require('../../../../../aios-inference-lab/iq3.cjs');
const root='docs/benchmark/inference-sets/',exe='output/aios-lab/release/aios-lab.exe';
const cfg=JSON.parse(fs.readFileSync(root+'records/0087-iq3/base.txt','utf8').split('\n')[0]);
function run(tag) {
 const [,mode]=tag.match(/^(base|probe|cold|fuse|guard|wide|ready)\d+$/)||[];
 assert(mode,tag);
 const dir=__dirname+'/',probe=mode==='probe'||mode==='guard',four=mode==='cold'||mode==='fuse';
 const set=root+(mode==='guard'?'records/0068-q8-cold/quick.tsv':'0091-verify8.tsv');
 const opts={...cfg.opts,AIOS_CPU_WAVE:four?'4':'1',AIOS_LAB_Q8_DENSE:'1',AIOS_LAB_Q8_ASYNC:'1',
  AIOS_CPU_WAVE_DEPTH:probe?'7':'auto',AIOS_LAB_VERIFY8:probe?'1':'0',
  AIOS_LAB_PHASE_STATS:'1',AIOS_LAB_MOE_STATS:'1',AIOS_LAB_CORE_STATS:'1',
  AIOS_LAB_COLD_FUSE:mode==='fuse'?'decode':'0',AIOS_LAB_HOT_K:'39',
  AIOS_LAB_HOT_PROFILE:root+'records/0066-q8-hot/routes.tsv'};
 const wide=mode==='wide'||mode==='ready';
 if(wide)Object.assign(opts,{AIOS_CPU_WAVE:'8',AIOS_Q4_THREADS:'12',AIOS_LAB_COLD_FUSE:mode==='ready'?'decode':'0'});
 const files=[exe,'output/aios-lab/release/aios_dx12.dll',set,opts.AIOS_LAB_HOT_PROFILE,...Object.keys(cfg.hashes).slice(2)];
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const hashes=Object.fromEntries(files.map(f=>[f,digest(fs.readFileSync(f))]));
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
 assert.equal(get('done').length,mode==='guard'?4:32);
 assert.equal(get('wave').length,wide?4:four?8:get('done').length);
 assert.equal(get('hot_k')[0].split(' ')[0],'hot_k=39');
 assert.match(get('dense_calls')[0],/overlap=true/);
 assert.equal(get('verify8').length>0,probe);
 if(probe)assert(get('verify8').some(l=>l.includes(' width=8 ')));
 if(mode==='fuse'||mode==='ready')assert.match(get('cold_jobs')[0],/^cold_jobs=[1-9]/);
 console.log(get('verify8').filter(l=>l.includes(' width=8 ')).length,'full steps',get('cold_jobs')[0]||'');
}
for(const tag of process.argv.slice(2))run(tag);

