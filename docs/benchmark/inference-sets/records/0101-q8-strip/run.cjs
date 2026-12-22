// Run one inference process at a time. Keep the log even on assertion failure.
const fs=require('node:fs'), assert=require('node:assert/strict'), crypto=require('node:crypto');
const {spawn,spawnSync}=require('node:child_process');
const root='docs/benchmark/inference-sets/',dir=__dirname+'/';
const lines=file=>fs.readFileSync(file,'utf8').trim().split(/\r?\n/);
const cfg=JSON.parse(lines(dir+'../0099-q8-tail/base2_1.txt')[0]);
const digest=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const signature=l=>l.replace(/ ttft=.* tokens=/,' ');
function run(tag){
 const [,mode,w]=tag.match(/^(base|clean|layout|tail|slots|anchor)([1248])_\d+$/)||[];
 assert(mode,tag);
 const width=+w,before=mode==='base',anchor=mode==='anchor';
 const archive={layout:'0098-q8-layout/mix',tail:'0099-q8-tail/base',slots:'0100-q8-slots/plan',anchor:'0097-q8-mtp/cpu'}[mode];
 const ref=archive?'../'+archive+w+'_1.txt':'base'+w+'_1.txt';
 const source=archive?JSON.parse(lines(dir+ref)[0]):cfg;
 const set=archive?source.args[1].slice(6):root+(width===1?'0101-strip.tsv':'records/0101-q8-strip/short.tsv');
 const opts=archive?{...source.opts}:{...cfg.opts,AIOS_CPU_WAVE:w,AIOS_Q4_THREADS:width===8?'12':'10',
   AIOS_LAB_COLD_FUSE:width===8?'decode':'0',AIOS_LAB_HOT_K:'39',AIOS_LAB_Q8_COMPACT:'0',
   AIOS_LAB_Q8_TOGETHER:'0',AIOS_LAB_Q8_SWAP:'0',AIOS_LAB_Q8_STEP_STATS:'0'};
 delete opts.AIOS_LAB_Q8_LRU_PLAN;
 delete opts.AIOS_LAB_Q8_TAIL_THREADS;
 const exe='output/aios-lab/release/aios-lab.exe';
 const binary=before?'output/aios-lab-0101-before/aios-lab.exe':exe;
 opts.AIOS_QWEN4_EXE=binary;
 const args=archive?source.args:[cfg.args[0],'--set='+set,'16','96'];
 const files=[set,...Object.keys(source.hashes).slice(1).filter(f=>!f.endsWith('.plan'))];
 // Stable keys for the reference reader. Hash the actual selected binary and its adjacent DLL.
 const hashes=Object.fromEntries(files.map(f=>[f,digest(f.replace('output/aios-lab/release/',binary.slice(0,binary.lastIndexOf('/')+1)))]));
 for(const f of files.slice(1))if(!f.startsWith('output/aios-lab/'))assert.equal(hashes[f],source.hashes[f],f);
 for(const line of lines(dir+(before?'../0100-q8-slots/':'')+'freeze.sha256')){
   const [h,f]=line.split('  '),name=f.replaceAll('\\','/').replace(/^\.\//,'');
   if(hashes[name])assert.equal(hashes[name],h.toLowerCase());
 }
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
 const compact=archive&&!anchor;
 assert.match(get('hot_k')[0],compact?/^hot_k=42 .*compact=true$/:/^hot_k=39 /);
 assert.match(get('dense_calls')[0],/overlap=true/);
 assert.match(get('waves')[0],/wfmt=Q8 .*residual=false .*mtp=true kv=fp32 .*vnni=Q16 .*joint=true/);
 if(!anchor)assert.match(get('waves')[0],/ cap=104 /);
 assert.match(get('mtp_batch')[0],/kv_only=[1-9]/);
 if(width===8)assert.match(get('cold_jobs')[0],/^cold_jobs=[1-9]/);
 const stripped=compact&&[2,4].includes(width);
 assert.equal(get('q8_stripped').length,stripped?n/width:0);
 for(const key of ['shared_cpu','state_swap'])assert.equal(get(key).length,compact&&!stripped?n/width:0);
 assert.equal(get('cpu_limits').length+get('q8_lru_slots').length,0);
 if(opts.AIOS_LAB_Q8_STEP_STATS==='1'){
   assert.equal(get('wave_init').length,n/width);
   assert(get('step_stats').length>0&&get('step_stats').every(l=>l.includes(' limit=0 ')));
 }
 const other=lines(dir+ref);
 assert.deepEqual(get('request'),other.filter(l=>l.startsWith('request=')));
 assert.deepEqual(get('done').map(signature),other.filter(l=>l.startsWith('done=')).map(signature));
 const sum=k=>get('wave').reduce((s,l)=>s+Number(l.match(new RegExp(' '+k+'=([\\d.]+)'))[1]),0);
 console.log(tag, n, 'matched', (sum('decoded')/(sum('last')-sum('first'))).toFixed(3),'tokens/s');
}
for(const tag of process.argv.slice(2))run(tag);
