const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync,spawn}=require('node:child_process');
const {digest}=require('../../../../../aios-inference-lab/iq3.cjs');
const root='docs/benchmark/inference-sets/',exe='output/aios-lab/release/aios-lab.exe';
const cfg=JSON.parse(fs.readFileSync(root+'records/0087-iq3/base.txt','utf8').split('\n')[0]);
const modes={a:[],h:['CHAIN'],d:['DENSE'],p:['DENSE','ASYNC'],g:['GLOBAL'],z:['CHAIN','DENSE','ASYNC','GLOBAL']};
function run(dir,tag,set,mode,verify,k,width){
 assert(Object.hasOwn(modes,mode));
 const opts={...cfg.opts,AIOS_CPU_WAVE:String(width),AIOS_DX_VERIFY:verify?'1':'0',AIOS_LAB_PHASE_STATS:'1'};
 for(const key of modes.z)opts['AIOS_LAB_Q8_'+key]=modes[mode].includes(key)?'1':'0';
 const files=[exe,'output/aios-lab/release/aios_dx12.dll',set,...Object.keys(cfg.hashes).slice(2)];
 if(k){
  opts.AIOS_LAB_HOT_K=String(k);
  opts.AIOS_LAB_HOT_PROFILE=root+'records/0066-q8-hot/routes.tsv';
  files.push(opts.AIOS_LAB_HOT_PROFILE);
 }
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
}
for(const tag of process.argv.slice(2)){
 const [,kind,mode]=tag.match(/^(quick|wide|fixed|speed|multi|long)([ahdpgz])\d+$/)||[];
 const quick=['quick','wide'].includes(kind);
 const set=root+(quick?'records/0068-q8-cold/quick.tsv':kind==='fixed'?'0087-iq3.tsv':kind==='long'?'records/0090-q8-pipeline/long.tsv':'0090-q8.tsv');
 run(__dirname+'/',tag,set,mode,quick,Number(process.env.K90||34),kind==='wide'?8:kind==='multi'?4:1);
 const lines=fs.readFileSync(__dirname+'/'+tag+'.txt','utf8').split(/\r?\n/);
 const get=k=>lines.find(l=>l.startsWith(k+'='));
 console.log(get('q8_chain'),get('dense_calls'),get('global_steps'));
 assert(get('q8_chain').startsWith('q8_chain='+modes[mode].includes('CHAIN')));
 assert.equal(!!get('dense_calls'),modes[mode].includes('DENSE'));
 if(get('dense_calls'))assert(get('dense_calls').includes('overlap='+modes[mode].includes('ASYNC')));
 assert.equal(!!get('global_steps'),modes[mode].includes('GLOBAL'));
 assert.equal(lines.filter(l=>l.startsWith('done=')).length,quick?4:kind==='long'?1:32);
}

