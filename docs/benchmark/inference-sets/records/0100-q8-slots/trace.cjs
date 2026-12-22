// Reproduce the original 0099 inputs and verify the frozen Lab binary first.
const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const {spawnSync}=require('node:child_process');
const lines=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
for(const tag of process.argv.slice(2)){
  const ref={train:'base2_1',test:'old2_1'}[tag];assert(ref);
  const src=lines(__dirname+'/../0099-q8-tail/'+ref+'.txt'),cfg=JSON.parse(src[0]);
  for(const [f,h] of Object.entries(cfg.hashes))
    assert.equal(crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex'),h,f);
  const base=__dirname+'/'+tag;
  const path='docs/benchmark/inference-sets/records/0100-q8-slots/'+tag+'.bin';
  assert(!fs.existsSync(path));assert.equal(cfg.opts.AIOS_LAB_HOT_K,'42');
  Object.assign(cfg.opts,{AIOS_LAB_Q8_SLOTS:'96',AIOS_LAB_STAGE_TRACE:path});
  const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
  const fd=fs.openSync(base+'.txt','wx');
  fs.writeSync(fd,JSON.stringify(cfg)+'\n');
  const r=spawnSync(process.execPath,cfg.args,{env:{...env,...cfg.opts},stdio:['ignore',fd,fd],windowsHide:true});
  fs.writeSync(fd,JSON.stringify({tag,status:r.status})+'\n');fs.closeSync(fd);
  assert.equal(r.status,0);
  const raw=lines(base+'.txt'),sig=arr=>arr.filter(l=>/^(request|done)=/.test(l)).map(l=>l.replace(/ ttft=.* tokens=/,' '));
  assert.deepEqual(sig(raw),sig(src));assert.equal(sig(raw).length,64);
  assert.match(raw.find(l=>l.startsWith('waves=')),/^waves=2 .*cap=96 .*joint=true/);
  const len=fs.statSync(path).size;
  assert(raw.includes('stage_trace_bytes='+len));
  console.log(tag,len,'bytes, matched 32/32');
}
