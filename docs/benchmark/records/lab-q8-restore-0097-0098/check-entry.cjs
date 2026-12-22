const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync}=require('node:child_process');
const prefix='docs/benchmark/inference-sets/records/';
const lines=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const original=lines(prefix+'0098-q8-layout/guard1_3.txt');
for (const version of ['0097','0098']){
  const args=['tools/qwen4-history.cjs',version,'--wave=1','--trace','--set='+prefix+'0068-q8-cold/quick.tsv'];
  const logfile=__dirname+'/entry'+version+'.txt';
  const fd=fs.openSync(logfile,'wx');
  fs.writeSync(fd,JSON.stringify({args})+'\n');
  const r=spawnSync(process.execPath,args,{stdio:['ignore',fd,fd],windowsHide:true});
  fs.writeSync(fd,JSON.stringify({status:r.status})+'\n');
  fs.closeSync(fd); assert.equal(r.status,0);
  const raw=lines(logfile);
  for(const k of ['request=','done=']){
    const pick=arr=>arr.filter(l=>l.startsWith(k)).map(l=>l.replace(/ ttft=.* tokens=/,' '));
    assert.equal(pick(raw).length,4); assert.deepEqual(pick(raw),pick(original));
  }
  const swapped=raw.filter(l=>l.startsWith('state_swap='));
  assert.equal(swapped.length,version==='0097'?0:4);
  assert(raw.some(l=>l.startsWith(version==='0097'?'hot_k=39 ':'hot_k=42 ')));
  console.log(version,'4/4 token matches');
}
