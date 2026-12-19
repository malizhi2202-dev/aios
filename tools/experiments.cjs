// Query the decision log without building any binary or loading model weights.
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const base = path.join(root, 'docs/benchmark');
const ledger = 'docs/benchmark/EXPERIMENTS.md';
const decisions = new Set(['已采用','实验保留','部分通过','不采用','回退','未复现','已修复','诊断','失败','中断','历史版本','未测','进行中']);

function parse(md) {
  const rows = [];
  for (const [i, line] of md.split(/\r?\n/).entries()) {
    if (!line.startsWith('| [')) continue;
    const cells = line.slice(1, -1).split('|').map(s => s.trim());
    const match = cells[0].match(/^\[([A-Za-z0-9_-]+)\]\(([^)]+)\)$/);
    if (!line.endsWith('|') || !match || cells.length !== 6 || cells.some(x => !x))
      throw Error(ledger + ':' + (i + 1) + ' 请检查编号、证据链接和六列内容');
    const [, id, file] = match;
    rows.push({id, file, line, cells: cells.slice(1)});
  }
  return rows;
}

function check(md, rows, dir = base) {
  const errors = [];
  const seen = new Set();
  const links = new Set(Array.from(md.matchAll(/\]\(([^)#]+)(?:#[^)]*)?\)/g), m => m[1]));
  for (const file of links) {
    const target = path.resolve(dir, file);
    if (!fs.existsSync(target) || !fs.statSync(target).isFile()) errors.push('缺少文件 ' + file);
  }
  for (const {id, file, cells} of rows) {
    if (seen.has(id.toLowerCase())) errors.push('重复编号 ' + id);
    seen.add(id.toLowerCase());
    if (!decisions.has(cells[2])) errors.push('未知决定 ' + id + ' ' + cells[2]);
    const n = file.match(/^inference-sets\/records\/(\d+)-/);
    if (n && id.split('-')[0] !== n[1]) errors.push('编号与证据不符 ' + id);
  }

  const sets = new Set();
  const entries = p => fs.readdirSync(path.join(dir, p), {withFileTypes: true});
  for (const {name} of entries('inference-sets')) {
    const m = name.match(/^(\d+)-.*\.tsv$/);
    if (!m) continue;
    const id = m[1];
    if (sets.has(id)) errors.push('重复题号 ' + id);
    sets.add(id);
    if (!rows.some(r => r.file.startsWith('inference-sets/records/' + id + '-')))
      errors.push('题集未登记 ' + name);
  }
  for (const prefix of ['inference-sets/records/', 'records/']) {
    for (const item of entries(prefix)) {
      const n = item.name.match(/^(\d+)-/);
      if (prefix === 'inference-sets/records/') {
        if (!n && item.name.startsWith('.')) continue;
        if (n && !sets.has(n[1])) errors.push('缺少对应题集 ' + item.name);
      } else if (!item.isDirectory()) continue; // Historical standalone files belong to BENCHMARK.md.
      const file = prefix + item.name;
      const registered = item.isDirectory()
        ? rows.some(r => r.file.startsWith(file + '/'))
        : rows.some(r => r.line.includes('](' + file + ')'));
      if (!registered) errors.push('证据未登记 ' + file);
    }
  }
  if (errors.length) throw Error(errors.join('\n'));
  const open = rows.filter(r => r.cells[2] === '进行中').map(r => r.id);
  return (rows.length - open.length) + ' 条决定，' + sets.size + ' 套题，' + links.size + ' 个文件链接已核对'
    + (open.length ? '\n仍待结项（未计入决定） ' + open.join(', ') : '');
}

function matches(line, terms) {
  const text = line.toLowerCase();
  return terms.every(term => text.includes(term.toLowerCase()));
}

function run(args) {
  const md = fs.readFileSync(path.join(root, ledger), 'utf8');
  const rows = parse(md);
  if (args[0] === '--check') return console.log(check(md, rows));
  if (args[0] === '--history') {
    const terms = args.slice(1);
    if (!terms.length) throw Error('请给出断点关键词，如 --history VMware 串口');
    const lines = fs.readFileSync(path.join(root, 'AIOS-CHECKPOINT.md'), 'utf8').split(/\r?\n/);
    const found = lines.flatMap((line, i) => matches(line, terms) ? [(i+1) + ' ' + line] : []);
    console.log(found.join('\n') || '断点中没有匹配项');
    return;
  }
  if (args.some(s => s.startsWith('--'))) throw Error('用法：node tools/experiments.cjs [关键词 ... | --check | --history 关键词 ...]');
  // A GPU decision may mention the CPU as a reference in its explanation.
  const filters = args.filter(s => /^(?:cpu|gpu|packed|tensor|\d+(?:\.\d+)?b)$/i.test(s));
  const terms = args.filter(s => !decisions.has(s) && !filters.includes(s));
  const states = args.filter(s => decisions.has(s));
  const hits = rows.filter(r => (!states.length || states.includes(r.cells[2]))
    && matches(r.cells[0], filters)
    && matches([r.id, ...r.cells].join(' ').replace(/\[([^\]]+)\]\([^)]+\)/g, '$1'), terms));
  for (const {id, file, cells} of hits) {
    const [model, method, decision, reason, reuse] = cells;
    console.log('[' + id + '] ' + decision + ' · ' + model + ' · ' + method);
    console.log('  ' + (reason + '\n  ' + reuse).replace(/\[([^\]]+)\]\([^)]+\)/g, '$1'));
    const links = new Set([file, ...Array.from((reason + reuse).matchAll(/\]\(([^)]+)\)/g), m => m[1])]);
    for (const link of links) console.log('  ' + path.posix.normalize('docs/benchmark/' + link));
  }
  if (!hits.length) console.log('台账暂无匹配。可用 --history 查询断点，或减少关键词。');
}

if (require.main === module) {
  try { run(process.argv.slice(2)); }
  catch (e) { console.error(e.message); process.exitCode = 1; }
}
module.exports = {parse, check, matches};
