const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync,spawn}=require('node:child_process');
const {digest}=require('../../../../../aios-inference-lab/iq3.cjs');
const root='docs/benchmark/inference-sets/',exe='output/aios-lab/release/aios-lab.exe';
const cfg=JSON.parse(fs.readFileSync(root+'records/0093-q8-experts/base1.txt','utf8').split('\n')[0]);
function run(tag) {
 const [,mode]=tag.match(/^(base|quad|depth|pair|wide|both)\d+$/)||[];
 assert(mode,tag);
 const dir=__dirname+'/',wide=mode==='wide'||mode==='both';
 const set=root+(wide?'records/0094-q8-pair/short.tsv':'0094-pair.tsv');
 const quad=['pair','quad','both'].includes(mode),depth=['pair','depth','both'].includes(mode);
 const opts={...cfg.opts,AIOS_CPU_WAVE:wide?'8':'1',AIOS_Q4_THREADS:wide?'12':'10',
   AIOS_LAB_COLD_FUSE:wide?'decode':'0',AIOS_LAB_QUAD_HITS:quad?'1':'0',
   AIOS_LAB_ADAPT_DEPTH:depth?'1':'0',AIOS_LAB_DRAFT_PREFETCH:'0'};
 const files=[set,...Object.keys(cfg.hashes).filter(f=>!f.endsWith('/0093-experts.tsv'))];
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const hashes=Object.fromEntries(files.map(f=>[f,digest(fs.readFileSync(f))]));
 for(const f of files)if(f!==set)assert.equal(hashes[f],cfg.hashes[f],f);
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
 assert.equal(get('wave').length,wide?4:34);
 assert.match(get('hot_k')[0],/^hot_k=39 /);
 assert.match(get('dense_calls')[0],/overlap=true/);
 const exp=get('experiment');
 assert.equal(exp.length,quad||depth?get('wave').length:0);
 if(quad)assert(exp.some(l=>/quad_vectors=[1-9]/.test(l)));
 if(depth&&!wide)assert(exp.some(l=>/changes=[1-9]/.test(l)));
 assert(exp.every(l=>l.includes('adaptive='+(depth&&!wide))&&l.includes('draft_probes=0 ')));
 assert(get('wave').every(l=>l.includes('prefetch=0 useful=0 ')));
 if(wide)assert.match(get('cold_jobs')[0],/^cold_jobs=[1-9]/);
}
for(const tag of process.argv.slice(2))run(tag);
