// Run one inference process at a time. Keep the log even on assertion failure.
const fs=require('node:fs'), assert=require('node:assert/strict'), crypto=require('node:crypto');
const {spawn,spawnSync}=require('node:child_process');
const root='docs/benchmark/inference-sets/',dir=__dirname+'/';
const lines=file=>fs.readFileSync(file,'utf8').trim().split(/\r?\n/);
const cfg=JSON.parse(lines(dir+'../0099-q8-tail/base2_1.txt')[0]);
const digest=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const signature=l=>l.replace(/ ttft=.* tokens=/,' ');
function run(tag){
 const [,mode,w]=tag.match(/^(base|plan|old|replay)([1248])_\d+$/)||[];
 assert(mode,tag);
 const width=+w,old=['old','replay'].includes(mode),planned=['plan','replay'].includes(mode);
 const set=root+(old?'records/0098-q8-layout/short.tsv':width===1?'0100-slots.tsv':'records/0100-q8-slots/short.tsv');
 const opts={...cfg.opts,AIOS_CPU_WAVE:w,AIOS_Q4_THREADS:width===8?'12':'10',
   AIOS_LAB_COLD_FUSE:width===8?'decode':'0'};
 if(planned)opts.AIOS_LAB_Q8_LRU_PLAN=root+'records/0100-q8-slots/slots.plan';
 const files=[set,cfg.args[0],...Object.keys(cfg.hashes).slice(1)];
 const hashes=Object.fromEntries(files.map(f=>[f,digest(f)]));
 for(const f of files.slice(2))if(!f.startsWith('output/aios-lab/'))assert.equal(hashes[f],cfg.hashes[f],f);
 if(planned)hashes[opts.AIOS_LAB_Q8_LRU_PLAN]=digest(opts.AIOS_LAB_Q8_LRU_PLAN);
 for(const line of lines(dir+'freeze.sha256')){
   const [h,f]=line.split('  '),name=f.replaceAll('\\','/').replace(/^\.\//,'');
   if(hashes[name])assert.equal(hashes[name],h.toLowerCase());
 }
 const args=[cfg.args[0],'--set='+set,'16','96'];
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const fd=fs.openSync(dir+tag+'.txt','wx'),csv=fs.openSync(dir+tag+'.csv','wx');
 fs.writeSync(fd,JSON.stringify({opts,args,hashes})+'\n');
 const smi=spawn('nvidia-smi.exe',['--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu',
   '--format=csv,noheader,nounits','-lms','500'],{stdio:['ignore',csv,csv],windowsHide:true});
 const t=performance.now();
 const r=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd],windowsHide:true});
 smi.kill();fs.closeSync(csv);
 const end={tag,status:r.status,wall:(performance.now()-t)/1000};
 fs.writeSync(fd,JSON.stringify(end)+'\n');fs.closeSync(fd);
 console.log(end);assert.equal(r.status,0);
 const raw=lines(dir+tag+'.txt'),get=k=>raw.filter(l=>l.startsWith(k+'='));
 const n=lines(set).length-1;
 assert.equal(get('done').length,n);assert.equal(get('wave').length,n/width);
 assert.match(get('hot_k')[0],/^hot_k=42 .*compact=true$/);
 assert.match(get('dense_calls')[0],/overlap=true/);
 assert.match(get('waves')[0],/wfmt=Q8 .*cap=104 residual=false .*mtp=true kv=fp32 .*vnni=Q16 .*joint=true/);
 assert.match(get('mtp_batch')[0],/kv_only=[1-9]/);
 if(width===8)assert.match(get('cold_jobs')[0],/^cold_jobs=[1-9]/);
 for(const key of ['shared_cpu','state_swap','wave_init']){
   assert.equal(get(key).length,n/width);
   if(key!=='wave_init')assert(get(key).every(l=>l.endsWith('verify=false')));
 }
 assert.equal(get('cpu_limits').length,Number(planned));
 if(planned){
   assert.equal(get('q8_lru_slots')[0],'q8_lru_slots=4160 min=80 max=128');
   const caps=lines(opts.AIOS_LAB_Q8_LRU_PLAN)[1].split(' ').map(Number);
   const [allocated,peak]=get('cpu_limits')[0].match(/\[.*?\]/g).map(s=>JSON.parse(s));
   assert.deepEqual(allocated,caps); assert.deepEqual(peak,caps);
 }
 const ref=lines(old?dir+'../0099-q8-tail/old2_1.txt':dir+'base1_1.txt');
 if(old){
   const waves=require('./replay.json').test[planned?'plan':'base'].waves;
   assert.deepEqual(get('phase').map(l=>[+l.match(/pre_miss=(\d+)/)[1],+l.match(/gen_miss=(\d+)/)[1]]),waves.map(a=>[a.pre,a.gen]));
 }
 assert.deepEqual(get('request'),ref.filter(l=>l.startsWith('request=')).slice(0,n));
 assert.deepEqual(get('done').map(signature),ref.filter(l=>l.startsWith('done=')).slice(0,n).map(signature));
 const sum=k=>get('wave').reduce((s,l)=>s+Number(l.match(new RegExp(' '+k+'=([\\d.]+)'))[1]),0);
 console.log(tag, n, 'matched', (sum('decoded')/(sum('last')-sum('first'))).toFixed(3),'tokens/s');
}
for(const tag of process.argv.slice(2))run(tag);
