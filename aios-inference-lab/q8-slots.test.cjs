const test = require('node:test');
const assert = require('node:assert/strict');
const {parse, replay, allocate} = require('./q8-slots.cjs');

test('seeded layers and a truncated or corrupt Q8T2 stream', () => {
  function stream(ids) {
    const bytes = [...Buffer.from('Q8T2')];
    for (let i = 0; i < 40; i++)
      bytes.push(1, 77, 1, i, ids.length, ...ids.flatMap(id => [id, 2]));
    return Buffer.from(bytes);
  }
  const buf = stream([32, 77]);
  assert.deepEqual(parse(buf)[39], {seed: [77], rows: [{phase: 1, ids: [32, 77]}]});
  assert.throws(() => parse(buf.subarray(0, -1)));
  assert.throws(() => parse(stream([42, 42])));
  buf[7] = 39;
  assert.throws(() => parse(buf));
});

test('hits are pinned before eviction and reinserted ahead of misses', () => {
  const detail = [];
  const d = {seed: [1, 2, 3], rows: [
    {phase: 0, ids: [8, 3]},
    {phase: 1, ids: [9, 7]},
    {phase: 1, ids: [3, 8]},
  ]};
  assert.deepEqual(replay(d, 3, detail), {pre: 1, gen: 3, preGroups: 1, genGroups: 2});
  assert.deepEqual(detail, [1, 2, 1]);
});

test('budget is exact, ties favor uniform, and a valuable extra slot wins', () => {
  const data = Array.from({length: 40}, () => ({seed: [], rows: []}));
  assert.deepEqual(allocate(data, 104), Array(40).fill(104));
  data[5].rows = Array.from({length: 210}, (_, i) => ({phase: 1, ids: [i % 105]}));
  const result = allocate(data, 104);
  assert.equal(result.reduce((a, b) => a + b), 4160);
  assert.equal(result[5], 105);
  assert(result.every(n => n >= 80 && n <= 128));
  assert.throws(() => allocate(data, 129));
});
