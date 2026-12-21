// Repeat the previous 35B Lab smoke with the new shared DX12 DLL.
const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync}=require('node:child_process');
const d=__dirname+'/',ref=d+'../20261221-general-lab/final/';
const cfg=JSON.parse(fs.readFileSync(ref+'35.json','utf8'));
assert.equal(cfg.opts.AIOS_QWEN4_EXE,'output/aios-lab/release/aios-lab.exe');
if(!process.argv.includes('--check')){
  const base=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
  const result=spawnSync(process.execPath,cfg.args,{env:{...base,...cfg.opts},encoding:'utf8',windowsHide:true});
  fs.writeFileSync(d+'35.txt',result.stdout,{flag:'wx'});
  fs.writeFileSync(d+'35.err.txt',result.stderr,{flag:'wx'});
  fs.writeFileSync(d+'35.json',JSON.stringify({...cfg,status:result.status},null,2)+'\n',{flag:'wx'});
}
assert.deepEqual(JSON.parse(fs.readFileSync(d+'35.json')),{...cfg,status:0});
const outputs=p=>fs.readFileSync(p+'35.txt','utf8').split(/\r?\n/).filter(l=>/^(request=|done=|\{"text":)/.test(l)).map(l=>l.replace(/ ttft=\S+ total=\S+ /,' '));
const out=outputs(d);
assert.deepEqual(out,outputs(ref));
assert.equal(out.filter(l=>l.startsWith('done=')&&l.includes('output=16 stop=limit')).length,4);
const err=fs.readFileSync(d+'35.err.txt','utf8');
assert.match(err,/dx12_calls=[1-9]/);
assert.match(err,/hot_vectors=[1-9]/);
console.log('35B Lab Q8 4/4 request and output matches, DX12 head and experts active');
