const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync,spawn}=require('node:child_process');
const {digest}=require('../../../../../aios-inference-lab/iq3.cjs');
const root='docs/benchmark/inference-sets/',exe='output/aios-lab/release/aios-lab.exe';
const cfg=JSON.parse(fs.readFileSync(root+'records/0087-iq3/base.txt','utf8').split('\n')[0]);
function run(tag) {
 const [,long,mode]=tag.match(/^(long)?(base|quad|depth|read|mix|guard|wide|eight|pin)\d+$/)||[];
 assert(mode,tag);
 const dir=__dirname+'/',guard=mode==='guard'||mode==='pin',wide=mode==='wide'||mode==='eight';
 if(long)assert(!wide&&!guard);
 const set=root+(guard?'records/0068-q8-cold/quick.tsv':long?'records/0093-q8-experts/long.tsv':'0093-experts.tsv');
 const combo=mode==='mix'||guard;
 const opts={...cfg.opts,AIOS_CPU_WAVE:wide?'8':'1',AIOS_LAB_Q8_DENSE:'1',AIOS_LAB_Q8_ASYNC:'1',
  AIOS_CPU_WAVE_DEPTH:mode==='pin'?'2':'auto',AIOS_LAB_VERIFY8:'0',AIOS_Q4_THREADS:wide?'12':'10',
  AIOS_LAB_PHASE_STATS:'1',AIOS_LAB_MOE_STATS:'1',AIOS_LAB_CORE_STATS:'1',
  AIOS_LAB_COLD_FUSE:wide?'decode':'0',AIOS_LAB_HOT_K:'39',
  AIOS_LAB_QUAD_HITS:guard?'verify':combo||mode==='quad'||mode==='eight'?'1':'0',
  AIOS_LAB_ADAPT_DEPTH:combo||mode==='depth'?'1':'0',AIOS_LAB_DRAFT_PREFETCH:combo||mode==='read'?'1':'0',
  AIOS_LAB_HOT_PROFILE:root+'records/0066-q8-hot/routes.tsv'};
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
 assert.equal(get('done').length,guard?4:long?2:32);
 assert.equal(get('wave').length,wide?4:get('done').length);
 assert.equal(get('hot_k')[0].split(' ')[0],'hot_k=39');
 assert.match(get('dense_calls')[0],/overlap=true/);
 if(wide)assert.match(get('cold_jobs')[0],/^cold_jobs=[1-9]/);
 const exp=get('experiment');
 if(opts.AIOS_LAB_QUAD_HITS!=='0')assert(exp.some(l=>/quad_vectors=[1-9]/.test(l)));
 if(guard)assert(exp.every(l=>l.includes('checked=true')));
 if(mode==='pin')assert(exp.every(l=>l.includes('adaptive=false')));
 if(opts.AIOS_LAB_DRAFT_PREFETCH==='1')assert(exp.some(l=>/draft_probes=[1-9]/.test(l)));
 if(mode==='depth'||mode==='mix')assert(exp.some(l=>/changes=[1-9]/.test(l)));
}
for(const tag of process.argv.slice(2))run(tag);
