const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync,spawn}=require('node:child_process');
const {digest}=require('../../../../aios-inference-lab/iq3.cjs');
const root='docs/benchmark/inference-sets/',exe='output/aios-lab/release/aios-lab.exe';
const cfg=JSON.parse(fs.readFileSync(root+'records/0087-iq3/base.txt','utf8').split('\n')[0]);
function run(dir,tag,set,layers,gpu,verify,k,width=1){
 const opts={...cfg.opts,AIOS_CPU_WAVE:String(width),AIOS_LAB_GSQ_GPU:gpu?'1':'0',AIOS_LAB_GSQ_VERIFY:verify?'1':'0'};
 const files=[exe,'output/aios-lab/release/aios_dx12.dll',set,...Object.keys(cfg.hashes).slice(2)];
 if(layers){
  opts.AIOS_LAB_GSQ_LAYERS=layers;
  for(const layer of layers.split(','))for(const name of ['gate','up','down'])files.push('models/gsq-'+layer+'-'+name+'.bin');
 }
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
module.exports=run;
if(require.main===module){
 const [tag,layers,mode,k,width,suite]=process.argv.slice(2);
 const set=suite==='old'?root+'0087-iq3.tsv':root+'records/0068-q8-cold/quick.tsv';
 run(__dirname+'/',tag,set,layers==='off'?null:layers,mode!=='cpu',mode==='verify',+k,+width||1);
}
