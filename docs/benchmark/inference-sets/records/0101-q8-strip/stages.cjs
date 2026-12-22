// Counters overlap. Compare like-for-like columns, never sum across columns.
const fs = require('node:fs'), assert = require('node:assert/strict');
const read = name => fs.readFileSync(__dirname+'/'+name+'.txt','utf8').trim().split(/\r?\n/);
const sum = (lines,k)=>lines.reduce((s,l)=>s+Number(l.match(new RegExp('\\b'+k+'=([\\d.]+)'))[1]),0);
const fixed = x=>+x.toFixed(3);
function parts(tags){
  const logs=tags.map(read);
  for(const log of logs)assert.equal(JSON.parse(log.at(-1)).status,0);
  const all=logs.flat(), waves=all.filter(l=>l.startsWith('wave='));
  const phase=all.filter(l=>l.startsWith('phase='));
  const moe=all.filter(l=>/^moe=\d+ stage=gen /.test(l));
  const core=all.filter(l=>/^core=\d+ stage=gen /.test(l));
  for (const rows of [phase,moe,core]) assert.equal(rows.length,waves.length);
  const n=sum(waves,'decoded');
  const ms=k=>fixed(sum(phase,'gen_'+k)/n);
  return {tags,decoded_per_run:n/tags.length,miss_per_run:sum(phase,'gen_miss')/tags.length,
    accepted_per_run:sum(waves,'accepted')/tags.length,
    ms_per_token:fixed(1000*(sum(waves,'last')-sum(waves,'first'))/n),
    cold_wait:ms('wait'),hot_wait:ms('hot'),moe:ms('moe'),head:ms('head'),draft:ms('draft'),
    read:fixed(sum(moe,'read_ms')/n),linear_in:fixed(sum(core,'lin_in')/1e6/n),
    state:fixed(sum(core,'state')/1e6/n),save:fixed(sum(core,'save')/1e6/n)};
}
const rows = [];
for (const w of [1,2,4,8]) {
  const old = parts([1,2].map(i=>'../0097-q8-mtp/cpu'+w+'_'+i));
  const now = parts(['anchor'+w+'_1']);
  assert.equal(old.decoded_per_run,now.decoded_per_run);
  rows.push(old,now);
}
for(const i of [1,2,3])for(const mode of ['base','clean'])rows.push(parts([mode+'1_'+i]));
console.log(JSON.stringify(rows,null,2));
