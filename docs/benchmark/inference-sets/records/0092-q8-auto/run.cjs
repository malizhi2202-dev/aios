const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync,spawn}=require('node:child_process');
const {digest}=require('../../../../../aios-inference-lab/iq3.cjs');
const root='docs/benchmark/inference-sets/',exe='output/aios-lab/release/aios-lab.exe';
const frontend='aios-inference-lab/q8-auto.cjs';
const manual=__dirname+'/manual.tsv',dataset=root+'0092-auto.tsv';
const expected=[1,2,4,8,1,1,2,4,8,1];
function run(tag){
 const speed=/^(auto|manual)[1-4]$/.test(tag),pin=tag==='on'||tag==='off';
 assert(speed||pin||tag==='switch');
 const dir=__dirname+'/',set=tag.startsWith('manual')?manual:dataset;
 const opts={AIOS_LAB_HOT_K:'39',AIOS_LAB_PHASE_STATS:'1',AIOS_LAB_MOE_STATS:'1'};
 if(pin){
   opts.AIOS_Q4_THREADS=tag==='on'?'11':'9';
   opts.AIOS_LAB_COLD_FUSE=tag==='on'?'1':'0';
 }
 const questions=fs.readFileSync(dataset,'utf8').trim().split(/\r?\n/).slice(1).map(s=>s.split('\t')[6]);
 const input=speed?null:(pin?['/latency',questions[0],'/throughput',...questions.slice(1,3)]:
  ['/latency',questions[0],'/throughput',questions[1],'/auto','/wide-at 2',...questions.slice(2,4),
   '/wide-at 8',...questions.slice(4,6),'/wait 0',questions[6]]).concat('/exit').join('\n')+'\n';
 const args=[frontend,...(speed?['--set='+set]:['--limit=4','--trace'])];
 const files=[exe,'output/aios-lab/release/aios_dx12.dll',frontend,set,root+'records/0066-q8-hot/routes.tsv',
 'models/qwen4-parts/tiktoken.model','models/qwen4-parts/tokenizer_config.json','output/qwen4-q8-v1/hashes.tsv','output/qwen4-mtp-q8-v1/hashes.tsv'];
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const hashes=Object.fromEntries(files.map(f=>[f,digest(fs.readFileSync(f))]));
 const fd=fs.openSync(dir+tag+'.txt','wx');fs.writeSync(fd,JSON.stringify({opts,args,input,hashes})+'\n');
 const csv=fs.openSync(dir+tag+'.csv','wx');
 const smi=spawn('nvidia-smi.exe',['--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu','--format=csv,noheader,nounits','-lms','500'],{stdio:['ignore',csv,csv],windowsHide:true});
 const t=performance.now();
 const r=spawnSync(process.execPath,args,{input,env:{...env,...opts},stdio:['pipe',fd,fd],windowsHide:true});
 smi.kill();fs.closeSync(csv);
 const end={tag,status:r.status,wall:(performance.now()-t)/1000};
 fs.writeSync(fd,JSON.stringify(end)+'\n');fs.closeSync(fd);
 console.log(end);assert.equal(r.status,0);
 const lines=fs.readFileSync(dir+tag+'.txt','utf8').trim().split(/\r?\n/);
 const get=k=>lines.filter(l=>l.startsWith(k+'='));
 const schedule=get('schedule');
 const widths=speed?expected:pin?[1,2]:[1,1,2,2,1];
 assert.equal(get('preload_ready pid').length,1);
 assert.equal(get('done').length,widths.reduce((a,b)=>a+b));
 assert.equal(schedule.length,widths.length);
 schedule.forEach((s,i)=>{
  const n=widths[i],wide=speed?n===8:pin?i===1:i===1||i===2;
  const threads=pin?opts.AIOS_Q4_THREADS:wide?12:10;
  const cold=pin?(tag==='on'?'All':'Off'):wide?'Decode':'Off';
  assert(s.includes('lanes='+n+' ')&&s.includes('threads='+threads+' cold='+cold+' '),s);
 });
 console.log(tag,schedule.map(l=>l.match(/threads=(\d+) cold=(\w+)/).slice(1).join('/')).join(' '));
}
for(const tag of process.argv.slice(2))run(tag);

