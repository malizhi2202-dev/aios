// From the repository root. Default is a read-only verification. Never overwrite evidence.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
const sets='docs/benchmark/inference-sets/records/';
const short=sets+'0098-q8-layout/short.tsv';
const runs={
  after8:['0098','--wave=8','--trace','--set='+short],
  replay97:['0097','--wave=8','--replay'],
  replay98:['0098','--wave=8','--replay']
};
for(const ver of ['97','98'])for(const w of [1,2,4])
  runs['replay'+ver+'w'+w]=['00'+ver,'--wave='+w,'--replay'];
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const requested=process.argv.slice(2);
for(const name of requested)assert(Object.hasOwn(runs,name));
for(const name of requested.length?requested:Object.keys(runs)){
  const args=['tools/qwen4-history.cjs',...runs[name]],file=path.join(__dirname,name+'.txt');
  if(requested.length){
    const fd=fs.openSync(file,'wx');
    fs.writeSync(fd,JSON.stringify({args})+'\n');
    const t=performance.now();
    const p=spawnSync(process.execPath,args,{stdio:['ignore',fd,fd],windowsHide:true});
    fs.writeSync(fd,JSON.stringify({tag:name,status:p.status,wall:(performance.now()-t)/1000})+'\n');
    fs.closeSync(fd);
    if(p.error)throw p.error;
  }
  const w=Number(args[2].slice(7)),n=w===1?34:32;
  const ref=read(sets+(args[1]==='0097'?'0097-q8-mtp/cpu':'0098-q8-layout/mix')+w+'_1.txt');
  const raw=read(file);
  assert.deepEqual(JSON.parse(raw[0]),{args});
  assert.equal(JSON.parse(raw.at(-1)).status,0);
  const rows=(arr,k)=>arr.filter(l=>l.startsWith(k+'='));
  for(const k of ['request','done','schedule','mtp_batch','state_swap','dx12_calls']){
    const sig=arr=>rows(arr,k).map(l=>l.replace(/ ttft=.* tokens=/,' '));
    assert.deepEqual(sig(raw),sig(ref),name+' '+k);
  }
  assert.equal(rows(raw,'done').length,n);
  assert.equal(rows(raw,'wave').length,n/w);
  assert.equal(rows(raw,'schedule').length,n/w);
  for(const l of rows(raw,'schedule')){
    assert(l.includes(' lanes='+w+' '));
    assert(l.includes(w===8?' threads=12 cold=Decode ':' threads=10 cold=Off '));
  }
  console.log(name,n,'matched',n/w,'x',w,rows(raw,'waves')[0]);
}
