// Only replay the original cases. For each pair the sole command change is the executable.
const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const path=require('node:path'),{spawn,spawnSync}=require('node:child_process');
const dir=__dirname+'/';
const lines=file=>fs.readFileSync(file,'utf8').trim().split(/\r?\n/);
function spec(tag){
  const [,side,w]=tag.match(/^(base|clean|on|off|guard|fixed)([1248])_\d+$/);
  const old=['base','on','off'].includes(side), width=+w;
  if(side==='on'||side==='off')assert.equal(width,4);
  const ref=lines(dir+(width===1?'../base1_1.txt':'../../0098-q8-layout/mix'+w+'_1.txt'));
  const {args,opts,hashes}=JSON.parse(ref[0]);
  if(side==='off')opts.AIOS_LAB_Q8_TOGETHER=opts.AIOS_LAB_Q8_SWAP='0';
  const home=old?'output/aios-lab-0101-before/':
    side==='guard'?'output/aios-lab-0101-guard/':'output/aios-lab/release/';
  opts.AIOS_QWEN4_EXE=home+'aios-lab.exe';
  const freeze=lines(dir+(old?'../../0100-q8-slots/':side==='fixed'?'':'../')+'freeze.sha256');
  for(const file of Object.keys(hashes)){
    if(file.startsWith('output/aios-lab/release/')){
      const row=freeze.find(l=>l.endsWith('\\release\\'+path.basename(file)));
      hashes[file]=row.split(' ')[0].toLowerCase();
    }
  }
  return {side,old,width,home,ref,cfg:{args,opts,hashes}};
}
function run(tag){
  const {cfg,home}=spec(tag);
  for(const [file,h] of Object.entries(cfg.hashes)){
    const actual=file.replace('output/aios-lab/release/',home);
    assert.equal(crypto.createHash('sha256').update(fs.readFileSync(actual)).digest('hex'),h,actual);
  }
  const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
  const fd=fs.openSync(dir+tag+'.txt','wx'),csv=fs.openSync(dir+tag+'.csv','wx');
  fs.writeSync(fd,JSON.stringify(cfg)+'\n');
  const smi=spawn('nvidia-smi.exe',['--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu',
    '--format=csv,noheader,nounits','-lms','500'],{stdio:['ignore',csv,csv],windowsHide:true});
  const t=performance.now();
  const r=spawnSync(process.execPath,cfg.args,{env:{...env,...cfg.opts},stdio:['ignore',fd,fd],windowsHide:true});
  smi.kill();fs.closeSync(csv);
  const end={tag,status:r.status,wall:(performance.now()-t)/1000};
  fs.writeSync(fd,JSON.stringify(end)+'\n');fs.closeSync(fd);
  console.log(end);assert.equal(r.status,0);
  const raw=lines(dir+tag+'.txt'),{ref}=spec(tag);
  for(const k of ['request','done']){
    const sig=arr=>arr.filter(l=>l.startsWith(k+'=')).map(l=>l.replace(/ ttft=.* tokens=/,' '));
    assert.deepEqual(sig(raw),sig(ref),tag+' '+k);
  }
  assert(raw.some(l=>l.startsWith('waves=')&&l.includes(' cap=104 ')));
  const sum=k=>raw.filter(l=>l.startsWith('wave=')).reduce((s,l)=>s+Number(l.match(new RegExp(' '+k+'=([\\d.]+)'))[1]),0);
  console.log(tag,'matched',(sum('decoded')/(sum('last')-sum('first'))).toFixed(3),'tokens/s');
}
if(require.main===module)for(const tag of process.argv.slice(2))run(tag);
module.exports={spec,lines};
