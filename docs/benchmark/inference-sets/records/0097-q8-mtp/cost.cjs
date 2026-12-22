// Offline only. Run from the repository root. No engine calls or model files.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {execFileSync} = require('node:child_process');
const widths = [1, 2, 4, 8];
const tags = widths.flatMap(w => ['base', 'cpu'].flatMap(prefix =>
  [1, 2].map(r => prefix + w + '_' + r)));
// Reuse the experiment's checks for settings, prompt and output tokens, stop
// reasons, row counts, identical MTP decisions and complete process exits.
const audit = JSON.parse(execFileSync(process.execPath, [__dirname + '/audit.cjs', ...tags]));
const sum = xs => xs.reduce((a, b) => a + b, 0);
const field = (l, k) => {
  const m = l.match(new RegExp('\\b' + k + '=([\\d.]+)'));
  assert(m, k);
  return Number(m[1]);
};
function read(w, r) {
  const tag = 'cpu' + w + '_' + r;
  assert.equal(audit.runs[tag].cap, 108);
  const lines = fs.readFileSync(__dirname + '/' + tag + '.txt', 'utf8').split(/\r?\n/);
  const waves = lines.filter(l => l.startsWith('wave='));
  const cols = {};
  for (const k of ['phase', 'moe', 'hit_pair', 'overlap', 'core']) {
    cols[k] = lines.filter(l => l.startsWith(k + '=') &&
      (k === 'phase' || l.includes(' stage=gen ')));
    assert.equal(cols[k].length, waves.length);
    cols[k].forEach((l, i) => assert.equal(field(l, k), i));
  }
  return waves.map((wave, i) => {
    assert.equal(field(wave, 'wave'), i);
    const steps = Array.from(wave.matchAll(/\(([\d.]+), (\d+), (\d+), (\d+)\)/g),
      m => m.slice(1).map(Number)).slice(1);
    const ms = 1000 * (field(wave, 'last') - field(wave, 'first'));
    assert(Math.abs(sum(steps.map(s => s[0])) - ms) < 0.001);
    assert.equal(field(wave, 'decoded'), sum(steps.map(s => s[1] + s[3])));
    assert.equal(field(cols.core[i], 'snapshots'), field(wave, 'attempted') * 30);
    return {wave, steps, ms, ...Object.fromEntries(Object.entries(cols).map(([k, a]) => [k, a[i]]))};
  });
}
function costs(rows) {
  const S = (col, key) => sum(rows.map(r => field(r[col], key)));
  const n = S('wave', 'decoded'), ms = sum(rows.map(r => r.ms)) / n;
  const core = key => S('core', key) / 1e6 / n;
  const phase = key => S('phase', 'gen_' + key) / n;
  const expert = key => S('moe', key + '_ms') / n;
  const groups = S('overlap', 'groups');
  // Only disjoint first-level timers go into main. Subtimers are nested.
  const main = {
    moe: phase('moe'), draft: phase('draft'), head: phase('head'),
    mix: core('mix_att') + core('mix_ffn'), input: core('lin_in') + core('full_in'),
    output: core('lin_out') + core('full_out'), ple: core('ple'),
    prep: core('prep'), state: core('state'), kv: core('kv'),
    save: core('save'), rollback: core('rollback')
  };
  main.other = ms - sum(Object.values(main));
  const moe = {
    hit: expert('hit'), dense: expert('dense'), cold: expert('cold'),
    wait: phase('wait'), hot: phase('hot')
  };
  moe.other = main.moe - sum(Object.values(moe));
  const at = (key, i) => sum(rows.map(({wave}) => {
    const values = wave.match(new RegExp('\\b' + key + '=([\\d,]+)'))[1].split(',').map(Number);
    assert.equal(values.length, 4);
    return values[i];
  }));
  const mtp = {
    calls: S('core', 'calls'), rows: S('core', 'rows'), scored: S('wave', 'scored'),
    proposed: [0,1,2,3].map(i => at('proposed', i)), kept: [0,1,2,3].map(i => at('kept', i)),
    snapshots: S('core', 'snapshots')
  };
  assert.equal(sum(mtp.proposed), S('wave', 'attempted'));
  assert.equal(sum(mtp.kept), S('wave', 'accepted'));
  assert.equal(mtp.rows - sum(mtp.proposed) + sum(mtp.kept), n);
  const hits = S('moe', 'hits'), misses = S('phase', 'gen_miss');
  const totalJobs = 320 * mtp.rows - S('wave', 'decode_shared');
  const detail = {
    headDx: core('head_dx'), linIn: core('lin_in'), linOut: core('lin_out'),
    mixAtt: core('mix_att'), mixFfn: core('mix_ffn'),
    hits, misses, fused: S('phase', 'gen_fuse'), totalJobs,
    hitJobsPerLayer: hits / S('moe', 'layers'),
    smallHitJobs: S('hit_pair', 'small'), smallHitMs: S('hit_pair', 'small_ms') / n,
    groups, hidden: S('overlap', 'hidden'),
    span: groups ? S('overlap', 'span_ns') / 1e6 / n : null,
    tail: groups ? S('overlap', 'tail_ns') / 1e6 / n : null,
    hitWeightMiB: hits * 3.1875 / n, coldWeightMiB: misses * 3.1875 / n,
    snapshotMiB: mtp.snapshots * 2 / n,
    prefillFraction: S('wave', 'first') / S('wave', 'last')
  };
  return {n, ms, tps: 1000 / ms, main, moe, detail, mtp};
}
function stepCosts(waves) {
  const steps = waves.flatMap(w => w.steps);
  return [0, 1, 2, 3, 4].map(extra => {
    const group = steps.filter(s => s[2] === extra);
    assert(group.length && group.every(s => s[1] === 1));
    const kept = sum(group.map(s => s[3]));
    const ms = sum(group.map(s => s[0]));
    return {extra, calls: group.length, kept, msPerStep: ms / group.length,
      msPerToken: ms / (group.length + kept)};
  });
}
const report = {};
for (const w of widths) {
  const first = read(w, 1), second = read(w, 2), both = first.concat(second);
  const pooled = costs(both);
  assert(Math.abs(pooled.tps - audit.totals['cpu' + w].tps) < 1e-5);
  report[w] = pooled;
  if (w === 1) {
    report.single = {first: costs(first), second: costs(second),
      short: costs(both.filter(r => field(r.wave, 'wave') < 32)),
      long: costs(both.filter(r => field(r.wave, 'wave') >= 32)),
      steps: stepCosts(both), needMs: pooled.ms - 50};
  }
}
console.log(JSON.stringify(report, (_, v) => typeof v === 'number' ? +v.toFixed(5) : v, 2));
