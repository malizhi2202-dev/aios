const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync,spawn}=require('node:child_process');
const {digest}=require('../../../../../aios-inference-lab/iq3.cjs');
const root='docs/benchmark/inference-sets/',exe='output/aios-lab/release/aios-lab.exe';
const cfg=JSON.parse(fs.readFileSync(root+'records/0093-q8-experts/base1.txt','utf8').split('\n')[0]);
const program='aios-inference-lab/q8-auto.cjs';
const {tuneQ8}=require('../../../../../'+program);
const pick=(opts={})=>{
 const env={AIOS_CPU_RESIDUAL_DIR:'off',...opts};
 tuneQ8(env);
 return [env.AIOS_LAB_MTP_BATCH,env.AIOS_LAB_Q8_SLOTS];
};
assert.deepEqual(pick(),['1','auto']);
assert.deepEqual(pick({AIOS_LAB_MTP_BATCH:'0',AIOS_LAB_Q8_SLOTS:'96'}),['0','96']);
for(const k of ['AIOS_CPU_EXPERT_MIB','AIOS_LAB_STAGE_CACHE','AIOS_LAB_STAGE_TRACE','AIOS_LAB_Q8_GLOBAL','AIOS_LAB_LAYER_SLOTS','AIOS_CPU_REBALANCE']){
 assert.deepEqual(pick({[k]:'1'}),['1',undefined]);
}
for(const k of ['AIOS_LAB_IQ3_37','AIOS_LAB_GSQ_LAYERS','AIOS_CPU_Q8_MMAP','AIOS_CPU_RESIDUAL_DIR']){
 assert.deepEqual(pick({[k]:'1'}),[undefined,undefined]);
}
console.log('automatic settings, explicit overrides and exclusions passed');
function run(tag){
 const [,mode,w]=tag.match(/^(cpu|live)([1248])_\d+$/)||[];
 assert(mode);
 const width=+w,dir=__dirname+'/',wide=width>1;
 const set=root+(wide?'records/0097-q8-mtp/frames'+(width===8?'':w)+'.tsv':'0097-mtp.tsv');
 if(wide){
  const lines=fs.readFileSync(dir+'short.tsv','utf8').trim().split(/\r?\n/);
  const grouped=lines.map((l,i)=>i?l.replace(/^\d+\t/,Math.floor((i-1)/width)+'\t'):l).join('\n')+'\n';
  if(!fs.existsSync(set))fs.writeFileSync(set,grouped,{flag:'wx'});
  assert.equal(fs.readFileSync(set,'utf8').replaceAll('\r',''),grouped);
 }
 const opts={AIOS_CPU_WAVE:w,AIOS_LAB_PHASE_STATS:'1',AIOS_LAB_MOE_STATS:'1',AIOS_LAB_CORE_STATS:'1'};
 if(mode==='live')Object.assign(opts,{AIOS_LAB_HOT_K:'39',AIOS_LAB_Q8_SHARED:'1'});
 const files=[set,program,...Object.keys(cfg.hashes).filter(f=>!f.endsWith('/0093-experts.tsv'))];
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const hashes=Object.fromEntries(files.map(f=>[f,digest(fs.readFileSync(f))]));
 for(const f of files)if(f!==set&&f!==program&&!f.startsWith('output/aios-lab/'))assert.equal(hashes[f],cfg.hashes[f],f);
 const args=[program,'--set='+set];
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
 const count=wide?32:34;
 assert.equal(get('done').length,count);
 assert.equal(get('wave').length,count/width);
 assert.match(get('waves')[0],/mtp=true/);
 assert.match(get('dense_calls')[0],/overlap=true/);
 assert.match(get('mtp_batch')[0],/^mtp_batch=[1-9]\d* kv_only=[1-9]\d*/);
 assert.equal(get('requested_slots').length,1);
 assert.equal(get('shared_slot').length,mode==='live'?1:0);
 assert(get('schedule').every(l=>l.includes('pinned_threads=false pinned_cold=false')));
 const old=fs.readFileSync(dir+'base1_1.txt','utf8').split(/\r?\n/);
 const signature=l=>l.split(' ttft=')[0]+' '+l.split(' tokens=')[1];
 assert.deepEqual(get('request'),old.filter(l=>l.startsWith('request=')).slice(0,count));
 assert.deepEqual(get('done').map(signature),old.filter(l=>l.startsWith('done=')).slice(0,count).map(signature));
}
for(const tag of process.argv.slice(2))run(tag);
