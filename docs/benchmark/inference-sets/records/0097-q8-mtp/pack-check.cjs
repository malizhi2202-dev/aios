// CPU-only indexing check. No GPU dispatch. Run from the repo root with local Q8 weights.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const crypto = require('node:crypto');
const sha = data => crypto.createHash('sha256').update(data).digest('hex');
const hashFile = 'output/qwen4-q8-v1/hashes.tsv';
const routesFile = 'docs/benchmark/inference-sets/records/0066-q8-hot/routes.tsv';
const logs = [1,2,4,8].flatMap(w => [1,2].map(r =>
  fs.readFileSync(__dirname + '/cpu' + w + '_' + r + '.txt', 'utf8')));
const rooms = logs.map(log => {
  const hashes = JSON.parse(log.split('\n')[0]).hashes;
  for (const path of [hashFile, routesFile]) assert.equal(sha(fs.readFileSync(path)), hashes[path]);
  assert.match(log, /^hot_k=39 hot_mib=5265 /m);
  return Number(log.match(/^hot_room_mib=(\d+)/m)[1]);
});
const available = Math.min(...rooms) - 128;
const plan = [36,34].map(block => {
  const slotMiB = 40 * (1024 * 64 + 2048 * 16) * block / 2**20;
  const k = Math.min(45, Math.floor(available / slotMiB));
  return {block, slotMiB, k, weightMiB: k * slotMiB, leftMiB: available - k * slotMiB};
});
const counts = fs.readFileSync(routesFile,'utf8').trim().split(/\r?\n/).map(line =>
  line.trim().split(/\s+/).map(Number).sort((a,b) => b-a));
assert.equal(counts.length,40);
assert(counts.every(row => row.length === 256 && row[plan[1].k - 1] > 0));
const top = k => counts.reduce((s, row) => s + row.slice(0,k).reduce((a,b) => a+b,0),0);
const calibration = {total: top(256), selected: plan.map(p => top(p.k))};
// Write a group at a time. One 128-byte scale plane followed by 16 planes
// of 32 signed-byte quartets. Adjacent lanes retain contiguous uint loads.
function pack(src, blocks) {
  const dst = Buffer.alloc(src.length);
  let out = 0;
  for (let r = 0; r < src.length / (blocks * 34); r += 32) {
    for (let b = 0; b < blocks; b += 2) {
      assert.equal(out % 128, 0);
      for (let lane = 0; lane < 32; ++lane) {
        const i = ((r + lane) * blocks + b) * 34;
        dst.writeUInt16LE(src.readUInt16LE(i), out + 4 * lane);
        dst.writeUInt16LE(src.readUInt16LE(i + 34), out + 4 * lane + 2);
      }
      out += 128;
      for (let j = 0; j < 16; ++j) {
        for (let lane = 0; lane < 32; ++lane) {
          const i = ((r + lane) * blocks + b) * 34 + (j >= 8 ? 34 : 0) + 2 + 4 * (j % 8);
          dst.writeUInt32LE(src.readUInt32LE(i), out);
          out += 4;
        }
      }
    }
  }
  assert.equal(out, src.length);
  return dst;
}
// Independent random-access addressing for a shader lane, including slot offsets.
function check(src, packed, slot, rows, blocks) {
  const restored = Buffer.alloc(src.length);
  for (let r = 0; r < rows; ++r) {
    for (let b = 0; b < blocks; ++b) {
      const pair = ((slot * rows + r) >>> 5) * (blocks >>> 1) + (b >>> 1);
      const offset = pair * 2176 + (r & 31) * 4;
      const base = (r * blocks + b) * 34;
      const scale = (packed.readUInt32LE(offset) >>> ((b & 1) * 16)) & 65535;
      restored.writeUInt16LE(scale, base);
      for (let k = 0; k < 8; ++k) {
        const word = packed.readUInt32LE(offset + 128 * (1 + (b & 1) * 8 + k));
        restored.writeUInt32LE(word, base + 2 + k * 4);
      }
    }
  }
  assert(src.equals(restored));
}
const samples = [];
for (const layer of [0,39]) {
  for (const [name,rows,blocks] of [['gate_up_proj',1024,64], ['down_proj',2048,16]]) {
    const size = rows * blocks * 34;
    const path = 'output/qwen4-q8-v1/layers.' + layer + '.mlp.experts.' + name;
    assert.equal(fs.statSync(path).size, size * 256);
    const packed = Buffer.alloc(2 * size);
    const fd = fs.openSync(path,'r');
    try {
      const originals = [0,255].map((id, slot) => {
        const src = Buffer.alloc(size);
        assert.equal(fs.readSync(fd, src, 0, size, size * id), size);
        pack(src, blocks).copy(packed, slot * size);
        samples.push({layer, name, id, slot, size, sha256: sha(src)});
        return src;
      });
      originals.forEach((src, slot) => check(src, packed, slot, rows, blocks));
    } finally { fs.closeSync(fd); }
  }
}
console.log(JSON.stringify({rooms, reserveMiB:128, plan, calibration, samples,
  verifiedBytes: samples.reduce((s, row) => s + row.size, 0)}, null, 2));
