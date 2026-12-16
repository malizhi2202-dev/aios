// node tools/Summarize-InferenceSet.cjs RUN.txt [reverse-run.txt ...]
// Only pool runs for the same model, binaries, workload and mode.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const path = require('node:path');
const files = process.argv.slice(2);
assert.ok(files.length);
const sum = a => a.reduce((x,y) => x + y, 0);
function median(a) {
  const sorted = a.slice().sort((x,y) => x-y);
  return (sorted[(sorted.length - 1) >> 1] + sorted[sorted.length >> 1]) / 2;
}
function p95(a) {
  return a.slice().sort((x,y) => x-y)[Math.ceil(a.length * 0.95) - 1];
}
const runs = { A: [], B: [] };
let reference, hashes, mode, questions;
for (const file of files) {
  const [header, ...blocks] = fs.readFileSync(file,'utf8').split(/^RUN /m);
  const digest = Array.from(header.matchAll(/Hash\s*:\s*([0-9A-F]{64})/gi), m => m[1]);
  assert.ok(digest.length >= 3);
  assert.deepEqual(digest, hashes ??= digest, 'different workload or binaries');
  const title = header.trimStart().split(/\r?\n/)[0];
  const [order, count] = title.split(' ').slice(-2);
  const backend = title.match(/^(?:\S+ \S+ \S+ )?(packed|cpu|tensor) /)[1];
  assert.equal(backend, mode ??= backend, 'different backends');
  if (!questions) {
    const setPath = title.slice(title.indexOf(backend+' ') + backend.length + 1, title.lastIndexOf(' '+order+' '));
    const local = path.join(__dirname,'../docs/benchmark/inference-sets',path.basename(setPath));
    const raw = fs.readFileSync(fs.existsSync(setPath) ? setPath : local);
    assert.equal(crypto.createHash('sha256').update(raw).digest('hex'), digest[0].toLowerCase(), 'set digest');
    questions = raw.toString().trimEnd().split(/\r?\n/).slice(1).map(line=>line.split('\t'));
    assert.equal(questions.length, 32);
  }
  assert.equal(blocks.length, order.length, 'incomplete run');
  blocks.forEach((block, index) => {
    const [meta, ...lines] = block.split(/\r?\n/);
    const tag = meta[0];
    assert.equal(order[index], tag);
    assert.match(meta, / exit=0 /);
    const rows = lines.filter(l => l.startsWith('ROW\t')).map(l => {
      const [,round,b,id,n,hit,stop,t,end,f,pos,s,ids,stamps] = l.split('\t');
      const ts = JSON.parse(stamps);
      assert.equal(JSON.parse(ids).length, ts.length);
      assert.ok(ts.every((v,i)=>v>=0 && v<=+end && (!i || v>=ts[i-1])) && +end<=+t);
      const limit = +questions[+id][3];
      assert.ok(ts.length<=limit && +n+limit<=128);
      assert.equal(stop, ts.length===limit ? 'limit' : 'eos');
      return {round:+round, b:+b, id:+id, n:+n, hit:+hit, stop, t:+t, end:+end,
        f:+f, pos:+pos, saved:+s, ids, ts, gaps:ts.slice(1).map((x,i)=>(x-ts[i])/1000)};
    });
    assert.equal(rows.length, 33 * Number(count));
    const rounds = [];
    for (let r=0; r<Number(count); r++) {
      const group = rows.filter(x => x.round === r);
      assert.equal(group.length, 33);
      group.forEach((x,i)=>{
        assert.equal(x.id, i===32 ? 1 : i);
        assert.equal(x.b, i===32 ? 11 : Number(questions[i][0])+1);
      });
      const check = group.map(x => [x.b,x.id,x.n,x.stop,x.ids]);
      assert.deepEqual(check, reference ??= check, file+' '+meta+' round '+r);
      rounds.push(group);
    }
    const mib = key => Number(meta.match(new RegExp(key+'=(\\d+)'))[1])/1048576;
    runs[tag].push({rounds, privateMiB:mib('privatePeak'), workingSetMiB:mib('peak')});
  });
}
function measure(rows) {
  const batches = [...new Map(rows.map(x => [x.b,x])).values()];
  return {
    requests:rows.length, tokens:sum(rows.map(x=>x.ts.length)),
    prefixTokens:sum(rows.map(x=>x.hit)),
    tok_s:sum(rows.map(x=>x.ts.length))*1e6/sum(batches.map(x=>x.t)),
    ttft_ms:median(rows.filter(x=>x.ts.length).map(x=>x.ts[0]/1000)),
    ttft95_ms:p95(rows.filter(x=>x.ts.length).map(x=>x.ts[0]/1000)),
    gap95_ms:p95(rows.flatMap(x=>x.gaps)),
    finish_ms:median(rows.map(x=>x.end/1000)),
    total_ms:sum(batches.map(x=>x.t))/1000,
    forwards:sum(batches.map(x=>x.f)), positions:sum(batches.map(x=>x.pos)),
    template:sum(batches.map(x=>x.saved)),
  };
}
function summarize(items) {
  return Object.fromEntries(Object.keys(items[0]).map(k =>
    [k, Number(median(items.map(x=>x[k])).toFixed(3))]));
}
const output = {};
for (const [tag, data] of Object.entries(runs)) {
  assert.ok(data.length);
  const rounds = data.flatMap(x => x.rounds);
  const stats = {rounds:rounds.length,
    ...summarize(data.map(({privateMiB,workingSetMiB})=>({privateMiB,workingSetMiB})))};
  for (const [name,test] of Object.entries({
    all:x=>x.b<=10, solo:x=>x.b<=4, pair:x=>x.b===5||x.b===6,
    four:x=>x.b===7||x.b===8, eight:x=>x.b===9||x.b===10, replay:x=>x.b===11,
    short:x=>x.b<=10&&x.n<24, long:x=>x.b<=10&&x.n>=24,
  })) {
    stats[name] = summarize(rounds.map(rows=>measure(rows.filter(test))));
    if (name==='short'||name==='long') {
      // These rows may share a batch with the other length class.
      for (const key of ['tok_s','total_ms','forwards','positions','template']) delete stats[name][key];
    }
  }
  stats.scenes = {};
  for (const scene of new Set(questions.map(q=>q[5]))) {
    const items = rounds.map(rows=>measure(rows.filter(x=>x.b<=10 && questions[x.id][5]===scene)));
    const {requests, tokens, ttft_ms, gap95_ms, finish_ms} = summarize(items);
    stats.scenes[scene] = {requests, tokens, ttft_ms, gap95_ms, finish_ms};
  }
  output[tag] = stats;
}
console.log(JSON.stringify(output,null,2));
