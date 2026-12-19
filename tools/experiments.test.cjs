const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const {parse, check} = require('./experiments.cjs');
const md = fs.readFileSync(path.join(__dirname, '../docs/benchmark/EXPERIMENTS.md'), 'utf8');
const validate = s => check(s, parse(s));
const query = (...args) => execFileSync(process.execPath,
  [path.join(__dirname, 'experiments.cjs'), ...args], {encoding:'utf8'});

test('archived decisions are linked and the two 0025 models can be found separately', () => {
  assert.match(validate(md), /条决定/);
  assert.match(validate(md.replace('| 诊断 |', '| 进行中 |')), /仍待结项/);
  const output = query('0.6b','tile_mode');
  assert.match(output, /0025-06/);
  assert.doesNotMatch(output, /0025-A/);
  const report = query('4B','cpu','回退','不采用');
  assert.match(report, /0023-C/);
  assert.match(report, /0005/);
  assert.doesNotMatch(report, /\[FIVE\]/);
  assert.doesNotMatch(query('4B','CPU','已采用'), /\[P1\]/);
});

test('rejects missing evidence, duplicate IDs and missing fields without editing the archive', () => {
  const first = parse(md)[0];
  assert.throws(() => validate(md + '\n' + first.line), /重复编号/);
  assert.throws(() => validate(md.replace(first.file, 'absent-evidence-file.xyz')), /缺少文件/);
  assert.throws(() => parse(md.replace(first.line, '| [X](missing) |')), /六列内容/);
  assert.throws(() => validate(md.replace(first.line, first.line.replace(first.cells[2], '未知决定'))), /未知决定/);
});

test('detects an unregistered numbered set, a loose log and a diagnostic folder', () => {
  const omit = id => md.replace(parse(md).find(row => row.id === id).line, '');
  assert.throws(() => validate(omit('0024')), /题集未登记 0024/);
  assert.throws(() => validate(omit('0001')), /证据未登记 .*0001-mem2.txt/);
  assert.throws(() => validate(omit('POWER')), /证据未登记 records\/sky-power/);
});

test('spot-check the CPU decisions against archived measurements', () => {
  const root = '../docs/benchmark/inference-sets/records/';
  const rows = parse(md);
  for (const [id, file, arm, concurrency] of [
    ['0025-06', '0025-cpu-tiles/transfer-summary.json', 'learn', 64],
    ['0025-A', '0025-cpu-tiles/fresh-summary.json', 'route', 8],
    ['0023-C', '0023-cpu-pipe/fresh-summary.json', 'cache', 1],
  ]) {
    const cell = require(root + file).cells.find(c => c.arm === arm && c.c === concurrency);
    assert.ok(rows.find(r => r.id === id).cells[3].includes(cell.tps.toFixed(2)));
  }
});
