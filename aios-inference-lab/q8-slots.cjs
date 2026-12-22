// Offline calibration for Lab's 40-layer Q8T2 CPU route stream.
// A layer has a private LRU. Replaying each possible size independently
// gives the cost table for a fixed-total integer allocation.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const layers = 40, min = 80, max = 128;

function parse(bytes) {
  assert.equal(bytes.subarray(0, 4).toString(), 'Q8T2');
  let offset = 4, pass = 0;
  const take = () => {
    assert(offset < bytes.length, 'truncated route stream');
    return bytes[offset++];
  };
  const data = Array.from({length: layers}, () => ({seed: [], rows: []}));
  while (offset < bytes.length) {
    let stage;
    for (const [layer, d] of data.entries()) {
      if (!pass) {
        d.seed = Array.from({length: take()}, take);
        assert.equal(new Set(d.seed).size, d.seed.length);
      }
      const phase = take();
      assert(phase <= 1 && (stage === undefined || phase === stage));
      stage = phase;
      assert.equal(take(), layer, 'layer order');
      const ids = Array.from({length: take()}, () => {
        const id = take(), n = take();
        assert(n > 0 && n <= 16);
        return id;
      });
      assert(ids.length <= 128 && new Set(ids).size === ids.length);
      d.rows.push({phase, ids});
    }
    pass++;
  }
  assert(pass && data[0].rows.some(r => r.phase === 1), 'no decode routes');
  return data;
}

function replay(d, cap, detail) {
  const lru = d.seed.slice();
  const misses = [0, 0], groups = [0, 0];
  for (const {ids, phase} of d.rows) {
    const hits = [], cold = [];
    for (const id of ids) {
      const at = lru.indexOf(id);
      if (at < 0) cold.push(id);
      else {
        hits.push(id);
        lru.splice(at, 1);
      }
    }
    // All hits are removed before the first eviction. The runtime's
    // stable partition puts these hits ahead of misses on reinsertion.
    lru.unshift(...hits, ...cold);
    if (lru.length > cap) lru.length = cap;
    misses[phase] += cold.length;
    groups[phase] += Math.ceil(cold.length / 12);
    if (detail) detail.push(cold.length);
  }
  return {pre: misses[0], gen: misses[1], preGroups: groups[0], genGroups: groups[1]};
}

function allocate(data, slots) {
  assert(Number.isInteger(slots) && min <= slots && slots <= max);
  const budget = (slots - min) * layers;
  let dp = new Float64Array(budget + 1).fill(Infinity);
  dp[0] = 0;
  const choices = [];
  for (const d of data) {
    const next = new Float64Array(budget + 1).fill(Infinity);
    const choice = new Uint8Array(budget + 1);
    for (let cap = min; cap <= max; cap++) {
      const {pre, gen} = replay(d, cap);
      // Prefer decode reads 4:1. Break ties towards the uniform allocation.
      const cost = (4 * gen + pre) * 100000 + (cap - slots) ** 2;
      const extra = cap - min;
      for (let j = extra; j <= budget; j++) {
        const total = dp[j - extra] + cost;
        if (total < next[j]) {
          next[j] = total;
          choice[j] = cap;
        }
      }
    }
    dp = next;
    choices.push(choice);
  }
  assert(Number.isFinite(dp[budget]));
  let left = budget;
  const caps = choices.reverse().map(choice => {
    const cap = choice[left];
    left -= cap - min;
    return cap;
  }).reverse();
  assert.equal(left, 0);
  return caps;
}

module.exports = {parse, replay, allocate};
if (require.main === module) {
  const [trace, output, slots] = process.argv.slice(2);
  assert(trace && output && slots, 'usage: node q8-slots.cjs routes.bin output.plan slots');
  const caps = allocate(parse(fs.readFileSync(trace)), Number(slots));
  fs.writeFileSync(output, 'q8-lru-v1\n' + caps.join(' ') + '\n', {flag: 'wx'});
}
