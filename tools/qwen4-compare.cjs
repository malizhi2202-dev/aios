// Compare raw single-stream logs. Speed excludes the first token of every request.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const [a, b] = process.argv.slice(2);

function parse(file) {
  const lines = fs.readFileSync(file, 'utf8').trim().split(/\r?\n/);
  const requests = [];
  let current;
  let ended = false;
  for (const line of lines) {
    if (line.startsWith('request=')) {
      assert(!current && !ended, file);
      const [,id,limit,ids] = line.match(/^request=(\S+) limit=(\d+) ids=(\[.*\])$/);
      current = {id, limit:+limit, ids:JSON.parse(ids), next:[]};
    } else if (line.startsWith('pos=')) {
      const [,pos,next] = line.match(/^pos=(\d+) .* next=(\d+)$/);
      assert.equal(+pos, current.next.length);
      current.next.push(+next);
    } else if (line.startsWith('done=')) {
      const [,id,input,output,stop,ttft,total,tps,tokens] = line.match(
        /^done=(\S+) input=(\d+) output=(\d+) stop=(\w+) ttft=([\d.]+) total=([\d.]+) decode_tps=([\d.]+) tokens=(\[.*\])$/);
      assert.equal(current.id,id);
      assert.equal(current.ids.length,+input);
      const ids = JSON.parse(tokens);
      assert.equal(ids.length,+output);
      assert.deepEqual(ids,current.next.slice(+input-1));
      assert.equal(stop,[248044,248046].includes(ids.at(-1))?'eos':'limit');
      assert(ids.length<=current.limit && (stop==='eos'||ids.length===current.limit));
      assert(Math.abs((ids.length-1)/(total-ttft)-tps)<0.001);
      requests.push({...current,tokens:ids,stop,ttft:+ttft,total:+total,tps:+tps});
      current = null;
    } else if (line.startsWith('elapsed=')) {
      ended = true;
    }
  }
  assert(ended && !current && requests.length, 'incomplete '+file);
  return requests;
}
function aggregate(rows) {
  const steps=rows.reduce((s,r)=>s+r.tokens.length-1,0);
  const seconds=rows.reduce((s,r)=>s+r.total-r.ttft,0);
  return {steps,seconds,tps:steps/seconds};
}
const control=parse(a),candidate=parse(b);
assert.equal(control.length,candidate.length);
const rows=control.map((r,i)=>{
  const v=candidate[i];
  assert.equal(r.id,v.id);
  assert.equal(r.limit,v.limit);
  assert.deepEqual(r.ids,v.ids);
  const length=Math.max(r.tokens.length,v.tokens.length);
  let mismatch=null;
  for (let j=0;j<length;j++) if (r.tokens[j]!==v.tokens[j]){
    mismatch={index:j,from:r.tokens[j]??null,to:v.tokens[j]??null};
    break;
  }
  return {id:r.id,input:r.ids.length,outputs:[r.tokens.length,v.tokens.length],
    stops:[r.stop,v.stop],mismatch,tps:[r.tps,v.tps],ttft:[r.ttft,v.ttft]};
});
const before=aggregate(control),after=aggregate(candidate);
const changes=rows.filter(r=>r.mismatch||r.stops[0]!==r.stops[1]);
console.log(JSON.stringify({requests:rows.length,changed:changes.map(r=>r.id),
  control:before,candidate:after,speedup:after.tps/before.tps,
  faster:rows.filter(r=>r.tps[1]>r.tps[0]).length,
  ttftImproved:rows.filter(r=>r.ttft[1]<r.ttft[0]).length,rows},
  (_,v)=>typeof v==='number'?+v.toFixed(6):v,2));
if (changes.length) process.exitCode=1;
