// Offline Q8T2 replay only. The trace contains CPU jobs *after* K42 GPU filtering.
// Current jobs are pinned through the event, exactly as in the buffered scheduler.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const crypto = require('node:crypto');
const root = __dirname + '/../0077-q8-stage/';
const raw = fs.readFileSync(root + 'routes2.bin');
const plan = require(root + 'plan.json');
const rows = require('../0075-q8-hits/round1.json')[0].rows;
assert.equal(crypto.createHash('sha256').update(raw).digest('hex'), plan.traceSha256);
assert.equal(raw.subarray(0, 4).toString(), 'Q8T2');
assert.equal(rows.length, 32);
const initial = [], events = [];
let pos = 4;
for (const row of rows) {
  for (const [phase, key] of ['pre', 'gen'].entries()) {
    for (let i = 0; i < row[key + '_layers']; ++i) {
      if (events.length < 40) {
        const n = raw[pos++];
        initial.push([...raw.subarray(pos, pos + n)]);
        pos += n;
      }
      assert.equal(raw[pos++], phase);
      const layer = raw[pos++], n = raw[pos++];
      assert.equal(layer, i % 40);
      const ids = [];
      for (let j = 0; j < n; ++j) {
        ids.push(raw[pos++]);
        const vectors = raw[pos++];
        assert(vectors >= 1 && vectors <= 16);
      }
      assert.equal(new Set(ids).size, n);
      events.push({row: row.id, key, layer, ids});
    }
  }
}
assert.equal(pos, raw.length);
assert.equal(events.length, plan.events);
assert.deepEqual(initial.map(a => a.length), plan.seedCounts);
const makeArray = () => Array(256).fill(Infinity);
// For the offline reference only, expose the next event touching each expert.
// The other policies have no knowledge of later events.
const firstUse = initial.map(makeArray);
for (let i = events.length - 1; i >= 0; --i) {
  const e = events[i], next = firstUse[e.layer];
  e.future = e.ids.map(id => next[id]);
  for (const id of e.ids) next[id] = i;
}
function replay(cap, policy = 'lru', param = 0) {
  const layers = initial.map((seed, i) => ({
    cache: seed.slice(), protected: [], freq: new Uint16Array(256),
    clock: 0, next: firstUse[i].slice()
  }));
  const byRequest = rows.map(() => ({pre: 0, gen: 0, preGroups: 0, genGroups: 0}));
  for (const e of events) {
    const state = layers[e.layer], {cache, freq, next} = state;
    const hits = [], misses = [];
    assert(e.ids.length <= cap);
    for (const id of e.ids) {
      const k = cache.indexOf(id);
      if (k < 0) misses.push(id);
      else {
        cache.splice(k, 1);
        hits.push(id);
      }
    }
    const r = byRequest[e.row];
    r[e.key] += misses.length;
    r[e.key + 'Groups'] += Math.ceil(misses.length / 12);
    if (policy === 'second') {
      const keep = state.protected.filter(id => !hits.includes(id));
      state.protected = [...hits, ...keep].slice(0, param);
    } else if (policy === 'age') {
      if (++state.clock % param === 0) {
        for (let i = 0; i < freq.length; i++) freq[i] >>= 1;
      }
      for (const id of e.ids) ++freq[id];
    } else if (policy === 'future') {
      e.ids.forEach((id, j) => { next[id] = e.future[j]; });
    }
    while (cache.length + e.ids.length > cap) {
      let victim = cache.length - 1;
      if (policy === 'second') {
        while (victim >= 0 && state.protected.includes(cache[victim])) --victim;
        assert(victim >= 0);
      } else if (policy === 'age' || policy === 'future') {
        for (let j = victim - 1; j >= 0; j--) {
          const id = cache[j], old = cache[victim];
          if (policy === 'age' ? freq[id] < freq[old] : next[id] > next[old]) victim = j;
        }
      }
      cache.splice(victim, 1);
    }
    cache.unshift(...hits, ...misses);
  }
  if (cap === 96 && policy === 'lru') {
    for (const row of rows) for (const key of ['pre', 'gen']) {
      assert.equal(byRequest[row.id][key], row[key + '_miss']);
    }
  }
  const totals = subset => Object.fromEntries(Object.keys(subset[0]).map(k =>
    [k, subset.reduce((s, row) => s + row[k], 0)]));
  return {cap, policy, param, all: totals(byRequest), last16: totals(byRequest.slice(16)), byRequest};
}
const result = [replay(96), replay(108), replay(112),
  ...[54, 81].map(p => replay(108, 'second', p)),
  ...[16, 32, 64].map(p => replay(108, 'age', p)), replay(108, 'future')];
for (const r of result) {
  const deltas = r.byRequest.map((row, i) => row.gen - result[1].byRequest[i].gen);
  r.genLowerEqualHigher = [deltas.filter(x => x < 0).length, deltas.filter(x => x === 0).length,
    deltas.filter(x => x > 0).length];
}
console.log(JSON.stringify({trace: plan.traceSha256, events: events.length, result}, null, 2));
