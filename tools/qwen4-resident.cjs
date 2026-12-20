// Keep one local Q4 decoder alive across independent lines of text.
// node tools/qwen4-resident.cjs [output-token-limit] [auto|off|q4|full]
const fs = require('node:fs');
const path = require('node:path');
process.chdir(path.resolve(__dirname, '..'));
const [limit = '128', mode = process.env.AIOS_Q4_PRELOAD ?? 'auto'] = process.argv.slice(2);
if (!/^\d+$/.test(limit) || +limit < 1 || +limit > 2000 || !['auto','off','0','q4','full'].includes(mode))
  throw Error('Usage: node tools/qwen4-resident.cjs [1..2000] [auto|off|q4|full]');
const exe = process.env.AIOS_QWEN4_EXE || 'output/resident-auto/release/examples/qwen4.exe';
if (!fs.existsSync(exe)) throw Error('Build qwen4 first. See aios-inference/README.md');
Object.assign(process.env, {
  AIOS_QWEN4_EXE: exe, AIOS_CPU_WEIGHTS: 'q4', AIOS_CPU_JOINT: '1',
  AIOS_Q4_MTP: 'output/qwen4-mtp-q4-v1', AIOS_Q4_MMAP: process.env.AIOS_Q4_MMAP ?? '1',
  AIOS_Q4_PRELOAD: mode, AIOS_Q4_PASSES: '1', AIOS_CPU_HEADER: '0',
  AIOS_Q4_THREADS: '8', AIOS_QWEN4_PREFILL: 'chunked'
});
process.argv.splice(2, process.argv.length - 2, '--stay', limit, '256');
require('./qwen4-cpu.cjs');
