const fs = require('node:fs'), assert = require('node:assert/strict');
const lines = p => {
  const buf = fs.readFileSync(__dirname + '/' + p);
  const txt = (buf[0] === 0xff && buf[1] === 0xfe) ? buf.slice(2).toString('utf16le') : buf.toString('utf8').replace(/^\uFEFF/, '');
  return txt.trim().split(/\r?\n/);
};
const fields = l => Object.fromEntries([...l.matchAll(/(\w+)=([^ ]+)/g)].map(([, k, v]) => [k, Number.isNaN(+v) ? v : +v]));
const sum = a => a.reduce((x, y) => x + y, 0), avg = a => sum(a) / a.length;
const pct = (a, f) => a.slice().sort((x, y) => x - y)[Math.ceil(a.length * f) - 1];

function read(name, width, tsv = 'w' + width + '.tsv') {
  const src = lines(tsv).slice(1).map(l => l.split('\t'));
  const log = lines(name + '-' + width + '.txt'), h = fields(log.shift());
  const rows = [], waves = [];
  assert.equal(h.prefix, 0);
  assert.equal(h.weights, 'All');
  assert.equal(h.waves, width);
  assert.equal(h.joint, 'true');
  assert.equal(h.mtp, 'true');
  assert.equal(h.residual, 'false');
  assert.equal(h.threads, 8);
  assert.equal(h.cap, 88);
  assert.equal(h.kv, 'fp32');
  assert.equal(h.direct, 'true');
  let b, answer;
  for (const l of log) {
    const r = fields(l);
    if (l.startsWith('request=')) {
      const [, id, , limit, style, scene, prompt] = src[rows.length];
      assert.equal(r.request, +id);
      assert.equal(r.limit, +limit);
      rows.push({ id: +id, limit: +limit, style, scene, prompt, ids: JSON.parse(l.split('ids=')[1]) });
    } else if (l.startsWith('wave=')) {
      const times = JSON.parse(l.split('times=')[1].replaceAll('(', '[').replaceAll(')', ']'));
      assert.equal(r.wave, waves.length);
      assert.equal(r.lanes, width);
      assert.equal(sum(times.slice(1).map(([, n, , a = 0]) => n + a)), r.decoded);
      r.proposed = r.proposed.split(',').map(Number);
      r.kept = r.kept.split(',').map(Number);
      assert.equal(sum(r.proposed), r.attempted);
      assert.equal(sum(r.kept), r.accepted);
      b = { ...r, times, count: 0 };
      waves.push(b);
    } else if (l.startsWith('projections=') || l.startsWith('peak_bytes=')) {
      Object.assign(b, r);
    } else if (l.startsWith('done=')) {
      const row = rows[b.wave * width + b.count++];
      assert.equal(row.id, r.done);
      const tokens = JSON.parse(l.split('tokens=')[1]);
      assert.equal(tokens.length, r.output);
      answer = Object.assign(row, { tokens, stop: r.stop, elapsed: r.total, ttft: r.ttft });
    } else if (l.startsWith('{')) {
      answer.text = JSON.parse(l).text;
      answer = null;
    } else throw Error(l);
  }
  assert.equal(rows.length, src.length);
  const total = k => sum(waves.map(w => w[k] ?? 0));
  const sec = total('last') - total('first'), decoded = total('decoded');
  const full = waves.flatMap(w => w.times.slice(1).filter(t => t[1] === width));
  const perf = {
    name, width, vnni: h.vnni, depth: h.depth, decoded, sec, tps: decoded / sec,
    fullRounds: full.length,
    fullTps: full.length ? 1000 * sum(full.map(([, n, , a = 0]) => n + a)) / sum(full.map(t => t[0])) : 0,
    avgLane: avg(rows.filter(v => v.tokens.length > 1).map(v => (v.tokens.length - 1) / (v.elapsed - v.ttft))),
    e2e: (decoded + rows.length) / total('last'),
    ttft: pct(rows.map(v => v.ttft), .5),
    gap95: pct(waves.flatMap(b => b.times.slice(1).map(t => t[0])), .95),
    peak: Math.max(...waves.map(w => w.peak_bytes)) / 2 ** 30,
    misses: total('misses'), wait_ms: total('wait_ms'), moe_ms: total('moe_ms'),
    draft_ms: total('draft_ms'), attempted: total('attempted'), accepted: total('accepted'),
    byDepth: [0, 1, 2, 3].map(k => [sum(waves.map(b => b.proposed[k])), sum(waves.map(b => b.kept[k]))]),
  };
  return { perf, rows, waves };
}

function compare(a, b) {
  const diffs = [];
  for (const [i, x] of a.rows.entries()) {
    const y = b.rows[i];
    if (x.stop !== y.stop || JSON.stringify(x.tokens) !== JSON.stringify(y.tokens)) diffs.push(x.id);
  }
  return diffs;
}

if (require.main === module) {
  const reports = [];
  for (const w of [1, 2, 4, 8]) {
    const base = read('base', w), q16 = read('q16', w);
    reports.push({ width: w, base: base.perf, q16: q16.perf, diffs: compare(base, q16), ratio: q16.perf.tps / base.perf.tps });
  }
  console.log(JSON.stringify(reports, null, 2));
}
module.exports = { read, compare };
