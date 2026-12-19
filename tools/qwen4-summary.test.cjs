// Validate the variable number of confirmed outputs per CPU forward pass.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const {spawnSync} = require('node:child_process');

function summarize(t, accepted, extra, attempted=2, counters='shared=0', header='', switches='') {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(),'aios-summary-'));
  t.after(() => fs.rmSync(tmp,{recursive:true,force:true}));
  const input = path.join(tmp,'questions.tsv');
  const log = path.join(tmp,'decode.txt');
  const ids = [11,12,...Array.from({length:extra},(_,i)=>13+i)];
  const limit=Math.max(ids.length,2+attempted);
  if(ids.length<limit) ids[ids.length-1]=248046;
  fs.writeFileSync(input,'#v3\ttest\n0\t0\t1\t'+limit+'\tshort\tmath\tTest?\n');
  const step = 'ms=10 misses=1 moe_ms=2 slow_reads_ms=1 head_ms=1';
  const rows = [
    ...(header?[header]:[]),
    'request=0 limit='+limit+' ids=[1]',
    'pos=0 '+step+(header.includes('hybrid=true')?' attempted=0 accepted=0 row_reads=0 col_reads=1 guesses=0 correct=0 row_calls=0 col_calls=320 shared=0':'')+' next=11',
    'pos=1 '+step+' attempted='+attempted+' accepted='+accepted+' policy=Chain '+counters+' draft_ms=1 next=12',
    ...ids.slice(2).map((v,i)=>'pos='+(i+2)+' ms=0 bonus=1 next='+v),
    'peak_bytes=2048 cpu_ms=100',
    ...(switches?[switches]:[]),
    'done=0 input=1 output='+ids.length+' stop='+(ids.length<limit?'eos':'limit')+' ttft=0.01 total=0.02 decode_tps='+
      (ids.length-1)*100+' tokens='+JSON.stringify(ids),
    '{"text":"test"}','elapsed=0.05s'
  ];
  fs.writeFileSync(log,rows.join('\n'));
  return spawnSync(process.execPath,[path.join(__dirname,'qwen4-summary.cjs'),input,log],{encoding:'utf8'});
}

test('mixed experts account for prefill and speculative positions exactly once',t=>{
  const run=(mode,counts)=>summarize(t,1,1,1,'shared=0',
    'loaded_ms=3 columns=false channel_mode='+mode+' expert_bytes=3170304',counts);
  const result=run('guided','switch_q4=328 switch_q8=632');
  assert.equal(result.status,0,result.stderr);
  const all=JSON.parse(result.stdout).all;
  assert.equal(all.switch_q4,328);
  assert.equal(all.expert_read_mib_per_token,1.51172);
  assert.notEqual(run('guided','switch_q4=328 switch_q8=631').status,0);
  assert.notEqual(run('fixed','switch_q4=328 switch_q8=632').status,0);
  assert.notEqual(run('guided','').status,0);
});
test('expert read estimates match the active on-disk layout',t=>{
  const run=fields=>summarize(t,1,1,1,'shared=0','loaded_ms=3 '+fields);
  for (const [columns,bytes,mib] of [[true,3407872,1.625],[false,3342336,1.59375]]) {
    const r=run('columns='+columns+' expert_bytes='+bytes);
    assert.equal(r.status,0,r.stderr);
    assert.equal(JSON.parse(r.stdout).all.expert_read_mib_per_token,mib);
  }
  assert.notEqual(run('columns=true expert_bytes=3342336').status,0);
});
test('mixed layouts charge the bytes actually read and check all positions',t=>{
  const h='loaded_ms=2 hybrid=true columns=true expert_bytes=3407872';
  const counters='shared=20 row_calls=300 col_calls=320 row_reads=1 col_reads=1 guesses=1 correct=0 wait_ms=0 predict_ms=0 dispatch_ms=0';
  const run=fields=>summarize(t,1,1,1,fields,h);
  const r=run(counters);
  assert.equal(r.status,0,r.stderr);
  const a=JSON.parse(r.stdout).all;
  assert.equal(a.expert_read_mib_per_token,3.21875);
  assert.deepEqual(a.layouts,{row_reads:1,col_reads:1,row_calls:300,col_calls:320});
  for (const field of ['row_reads','col_calls']) {
    assert.notEqual(run(counters.replace(new RegExp(field+'=\\d+'),field+'=0')).status,0);
  }
});

test('a triple charges one forward and all three target positions',t=>{
  const r=summarize(t,2,2);
  assert.equal(r.status,0,r.stderr);
  const a=JSON.parse(r.stdout).all;
  assert.equal(a.decode_steps,3);
  assert.equal(a.target_positions,3);
  assert.equal(a.accepted,2);
  assert.equal(a.skipped,0);
  assert.equal(a.policies.Chain.accepted_two,1);
});
test('partial acceptance only counts the confirmed prefix',t=>{
  const r=summarize(t,1,1);
  assert.equal(r.status,0,r.stderr);
  const a=JSON.parse(r.stdout).all;
  assert.equal(a.decode_steps,2);
  assert.equal(a.target_positions,3);
  assert.equal(a.rejected,1);
  assert.equal(a.policies.Chain.partial,1);
});
test('depth constraints and expert reuse count once per verification',t=>{
  const counters='probing=0 lookahead=1 depth_stop=0 late_stop=1 shared=12 shared_later=7';
  const r=summarize(t,2,2,2,counters);
  assert.equal(r.status,0,r.stderr);
  const a=JSON.parse(r.stdout).all;
  assert.equal(a.late_stops,1);
  assert.equal(a.depth_stops,0);
  assert.equal(a.shared_later,7);
  for (const invalid of ['depth_stop=1','shared_later=13']) {
    const bad=summarize(t,2,2,2,counters+' '+invalid);
    assert.notEqual(bad.status,0);
    assert.match(bad.stderr,/AssertionError/);
  }
});
test('missing or surplus bonus outputs fail validation',t=>{
  for (const [accepted,extra] of [[2,1],[1,2],[0,1]]) {
    const r=summarize(t,accepted,extra);
    assert.notEqual(r.status,0);
    assert.match(r.stderr,/AssertionError/);
  }
});

test('three and four proposals count only a contiguous confirmed prefix',t=>{
  for(const n of [3,4]) for(const k of [1,n-1,n]){
    const r=summarize(t,k,k,n);
    assert.equal(r.status,0,r.stderr);
    const a=JSON.parse(r.stdout).all;
    assert.equal(a.decode_steps,k+1);
    assert.equal(a.target_positions,n+1);
    assert.equal(a.accepted,k);
    assert.equal(a.rejected,n-k);
  }
});

test('fast review validates window boundaries and the next retained depth',t=>{
  const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'aios-review-'));
  t.after(()=>fs.rmSync(tmp,{recursive:true,force:true}));
  const log=path.join(tmp,'decode.txt');
  const check=rows=>{
    fs.writeFileSync(log,rows.join('\n'));
    return spawnSync(process.execPath,[path.join(__dirname,'qwen4-policy-check.cjs'),log],{encoding:'utf8'});
  };
  // Native, Plain, Chain. Start directly in a restored hold.
  const rows=['loaded_ms=1 auto=true fast=true mtp=true cap=0 cursor=18 initial=Native block=3 passes=2 hold=384'];
  for(let i=0;i<17;i++) {
    const extended=i>=8 && i<16;
    const shift=i===7?1:i===15?-1:0;
    rows.push(`pos=${i} ms=150 wait_ms=0 policy=Native shared=0 probing=0 attempted=${extended?2:1} accepted=1 extend=${+extended} shift=${shift}`);
  }
  const valid=check(rows);
  assert.equal(valid.status,0,valid.stderr);
  assert.deepEqual(JSON.parse(valid.stdout).review,{up:1,down:1,extended:8,shortened:0});
  for(const index of [2,9]) {
    const bad=rows.slice();
    bad[index]=index===2?bad[index].replace('shift=0','shift=1'):bad[index].replace('extend=1','extend=0');
    const result=check(bad);
    assert.notEqual(result.status,0);
    assert.match(result.stderr,/AssertionError/);
  }
});
