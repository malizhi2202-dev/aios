// Split confirmed decode time by verification outcome. Excludes prefill and
// the first ID. A same-round bonus is already counted in the accepted pair.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
function analyze(name) {
  const dir = process.argv.includes('--reverse') ? 'reverse' : '.';
  const read = ext => fs.readFileSync(path.join(__dirname,dir,name+ext),'utf8');
  const {all,requests} = JSON.parse(read('.json'));
  const groups = {};
  let i=0, tokens=0, bonus=0;
  for (const line of read('.txt').split(/\r?\n/)) {
    if (line.startsWith('done=')) { i++; continue; }
    if (!line.startsWith('pos=')) continue;
    const step = Object.fromEntries([...line.matchAll(/(\w+)=([\d.]+)/g)].map(([,k,v])=>[k,+v]));
    if(step.pos<requests[i].input) continue;
    if(step.bonus) {bonus++; continue;}
    const key = step.accepted?'accepted':step.attempted?'rejected':step.draft_ms?'lowMargin':'plain';
    const group=groups[key]??={rounds:0,confirmed:0,ms:0,wait_ms:0,draft_ms:0};
    group.rounds++;
    const count=1+step.accepted;
    group.confirmed+=count;
    tokens+=count;
    for(const k of ['ms','wait_ms','draft_ms']) group[k]+=step[k];
  }
  assert.equal(i,requests.length);
  assert.equal(bonus,all.accepted??0);
  assert.equal(tokens,all.decode_steps);
  for(const g of Object.values(groups)) {
    g.mean_round_ms=g.ms/g.rounds;
    g.ms_per_output=g.ms/g.confirmed;
    g.mean_wait_ms=g.wait_ms/g.rounds;
  }
  const measured=Object.values(groups).reduce((a,g)=>a+g.ms,0);
  const gap_ms=all.decode_seconds*1000-measured;
  assert(Math.abs(gap_ms)<all.decode_seconds*10);
  return {tokens,unattributed_ms:gap_ms,groups};
}
console.log(JSON.stringify({control:analyze('control'),candidate:analyze('candidate')},
  (_,v)=>typeof v==='number'?+v.toFixed(3):v,2));
