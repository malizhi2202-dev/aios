// Run one inference process at a time. Keep the log even on assertion failure.
const fs=require('node:fs'), assert=require('node:assert/strict'), crypto=require('node:crypto');
const {spawn,spawnSync}=require('node:child_process');
const root='docs/benchmark/inference-sets/',dir=__dirname+'/';
const lines=file=>fs.readFileSync(file,'utf8').trim().split(/\r?\n/);
const cfg=JSON.parse(lines(dir+'../0097-q8-mtp/base1_1.txt')[0]);
const digest=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const signature=l=>l.replace(/ ttft=.* tokens=/,' ');
function run(tag){
 const [,mode,w]=tag.match(/^(check|guard|base|auto|cap|mix|plain|old|rev|quiet)([1248])_\d+$/)||[];
 assert(mode,tag);
 const width=+w, guard=['check','guard'].includes(mode), old=['old','rev'].includes(mode);
 const compact=mode!=='plain',k=compact?42:39, together=compact,swap=compact;
 const auto=['auto','mix','rev'].includes(mode), limited=['cap','mix'].includes(mode);
 const set=root+(guard?'records/0068-q8-cold/quick.tsv':old?'records/0098-q8-layout/short.tsv':
   width===1?'0099-tail.tsv':'records/0099-q8-tail/short.tsv');
 const opts={...cfg.opts,AIOS_CPU_WAVE:w,AIOS_Q4_THREADS:width===8?'12':'10',
   AIOS_LAB_COLD_FUSE:width===8?'decode':'0',AIOS_LAB_HOT_K:String(k),AIOS_LAB_MTP_BATCH:'1',
   AIOS_LAB_Q8_SLOTS:'104',AIOS_LAB_Q8_COMPACT:compact?'1':'0',AIOS_DX_VERIFY:mode==='check'?'1':'0',
   AIOS_LAB_Q8_TOGETHER:together?(guard?'verify':auto?'auto':'1'):'0',
   AIOS_LAB_Q8_TAIL_THREADS:limited?'8':'0',AIOS_LAB_Q8_STEP_STATS:mode==='quiet'?'0':'1',
   AIOS_LAB_Q8_SWAP:swap?(guard?'verify':'1'):'0'};
 const files=[set,cfg.args[0],...Object.keys(cfg.hashes).slice(1)];
 const hashes=Object.fromEntries(files.map(f=>[f,digest(f)]));
 for(const f of files.slice(2))if(!f.startsWith('output/aios-lab/'))assert.equal(hashes[f],cfg.hashes[f],f);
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
 assert.match(get('hot_k')[0],new RegExp('^hot_k='+k+' .*compact='+compact+'$'));
 assert.match(get('dense_calls')[0],/overlap=true/);
 assert.match(get('waves')[0],/wfmt=Q8 .*cap=104 residual=false .*mtp=true kv=fp32 .*vnni=Q16 .*joint=true/);
 assert.match(get('mtp_batch')[0],/kv_only=[1-9]/);
 if(width===8)assert.match(get('cold_jobs')[0],/^cold_jobs=[1-9]/);
 if(mode==='check')assert.match(get('hot_dispatches')[0],/hot_checked=[1-9]/);
 for(const [key,active] of [['shared_cpu',together],['state_swap',swap]]){
   assert.equal(get(key).length,active?n/width:0,key);
   if(active)assert(get(key).every(l=>l.endsWith('verify='+guard)));
 }
 if(swap)assert(get('state_swap').some(l=>l.includes('saves=')&&!l.includes('saves=0 ')));
 if(together&&width===1)assert(get('shared_cpu').some(l=>!l.includes('batches=0 ')));
 const ts=get('step_stats');
 if(mode==='quiet') assert.equal(ts.length,0);
 else {
   let index=0;
   for(const [wave,row] of get('wave').entries()){
     const times=JSON.parse(row.split(' times=')[1].replaceAll('(','[').replaceAll(')',']'));
     for(const [i,[,n,extra]] of times.entries()){
       const narrow=i>0&&width===2&&n===1&&n+extra<=2;
       assert(ts[index].startsWith('step_stats='+wave+' step='+i+' limit='+(limited&&narrow?8:0)+' together='+(together&&!(auto&&narrow))+' '));
       if(auto&&narrow)assert.match(ts[index],/ batches=0 /);
       index++;
     }
   }
   assert.equal(ts.length,index);
 }
 const ref=lines(guard?dir+'../0095-q8-split/guard1.txt':old?dir+'../0098-q8-layout/base2_1.txt':dir+'base1_1.txt');
 assert.deepEqual(get('request'),ref.filter(l=>l.startsWith('request=')).slice(0,n));
 assert.deepEqual(get('done').map(signature),ref.filter(l=>l.startsWith('done=')).slice(0,n).map(signature));
 const sum=k=>get('wave').reduce((s,l)=>s+Number(l.match(new RegExp(' '+k+'=([\\d.]+)'))[1]),0);
 console.log(tag, n, 'matched', (sum('decoded')/(sum('last')-sum('first'))).toFixed(3),'tokens/s');
}
for(const tag of process.argv.slice(2))run(tag);
