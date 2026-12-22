// Read-only report for the Lab Q8 wave logs. No compilation or inference.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const records = path.resolve(__dirname, '../docs/benchmark/inference-sets/records');
const [dir = '0100-q8-slots', control = 'base', candidate = 'plan'] = process.argv.slice(2);
const fixed = '0097-q8-mtp';
const layout = '0098-q8-layout';
const fmt = n => n.toFixed(2);
const delta = (a, b) => (a >= b ? '+' : '') + fmt((a / b - 1) * 100) + '%';

function measure(folder, prefix, width, expected) {
  let tokens = 0, seconds = 0, signature;
  for (const round of [1, 2]) {
    const tag = prefix + width + '_' + round;
    const file = path.join(records, folder, tag + '.txt');
    const lines = fs.readFileSync(file, 'utf8').trim().split(/\r?\n/);
    const cfg = JSON.parse(lines[0]), end = JSON.parse(lines.at(-1));
    const get = key => lines.filter(l => l.startsWith(key + '='));
    assert.equal(end.status, 0, file);
    assert.equal(end.tag, tag, file);
    assert(cfg.hashes['output/aios-lab/release/aios-lab.exe'], file);
    assert.match(get('waves')[0], new RegExp('^waves=' + width + ' .*wfmt=Q8 .*residual=false .*mtp=true .*joint=true'), file);
    assert.match(get('dx12_mode')[0], /^dx12_mode=head /, file);
    if (expected) {
      assert.match(get('waves')[0], new RegExp(' cap=' + expected.cap + ' '), file);
      assert.match(get('hot_k')[0], new RegExp('^hot_k=' + expected.k + ' '), file);
    }
    const done = get('done'), waves = get('wave');
    assert(done.length >= 32 && waves.length * width === done.length, file);
    const sig = [get('request'), done.map(l => l.replace(/ ttft=.* tokens=/, ' '))];
    assert.equal(sig[0].length, done.length, file);
    if (signature) assert.deepEqual(sig, signature, file + ' changed inputs or outputs');
    signature = sig;
    for (const [i, line] of waves.entries()) {
      const m = line.match(/^wave=(\d+) lanes=(\d+) first=([\d.]+) last=([\d.]+) decoded=(\d+) /);
      assert(m && +m[1] === i && +m[2] === width && +m[4] >= +m[3], file);
      const rows = done.slice(i * width, (i + 1) * width);
      assert.equal(+m[5], rows.reduce((s, l) => s + +l.match(/ output=(\d+)/)[1] - 1, 0), file);
      seconds += +m[4] - +m[3];
      tokens += +m[5];
    }
  }
  assert(seconds > 0 && tokens > 0);
  return {rate: tokens / seconds, signature};
}

const rows = [];
for (const [i, w] of [1, 2, 4, 8].entries()) {
  const original = measure(fixed, 'base', w, {cap: 96, k: 39});
  const anchor = measure(fixed, 'cpu', w, {cap: 108, k: 39});
  const mix = measure(layout, 'mix', w, {cap: 104, k: 42});
  assert.deepEqual(original.signature, anchor.signature);
  assert.equal(fmt(anchor.rate), ['18.92', '23.05', '26.78', '27.88'][i]);
  assert.equal(fmt(mix.rate), ['18.88', '20.55', '26.49', '28.98'][i]);
  const best = Math.max(anchor.rate, mix.rate);
  const a = measure(dir, control, w), b = measure(dir, candidate, w);
  assert.deepEqual(a.signature, b.signature, 'different inputs or outputs at width ' + w);
  rows.push([w, fmt(original.rate), fmt(anchor.rate), fmt(mix.rate), fmt(best),
    fmt(a.rate), fmt(b.rate), delta(b.rate, a.rate), delta(b.rate, anchor.rate), delta(b.rate, best)]);
}
console.log(dir, control, '→', candidate);
console.log('| 路数 | 0097 原基线 | 0097 固定参照 | 0098 组合 | 两组分档最高 | 本轮对照 | 本轮候选 | 同轮变化 | 距 0097 | 距分档最高 |');
console.log('| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
for (const row of rows) console.log('| ' + row.join(' | ') + ' |');
console.log('跨题集、缓存或构建的差值只表示数值距离。判断版本退步或刷新纪录需要同条件复测。');
