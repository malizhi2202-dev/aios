// Teacher-forced replay. Never report this timing as generated tokens/s.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const {spawnSync} = require('node:child_process');
const [source,width] = process.argv.slice(2);
assert(['1','2','mtp'].includes(width));
const lines = fs.readFileSync(source,'utf8').split(/\r?\n/);
const results = lines.filter(l=>l.startsWith('done='));
const inputs = lines.filter(l=>l.startsWith('request='));
assert.equal(results.length,1);
assert.equal(inputs.length,1);
const prompt = JSON.parse(inputs[0].split(' ids=')[1]);
const tokens = JSON.parse(results[0].split(' tokens=')[1]);
assert.equal(+results[0].match(/ input=(\d+)/)[1],prompt.length);
assert.equal(+results[0].match(/ output=(\d+)/)[1],tokens.length);
const exe = process.env.AIOS_QWEN4_EXE || 'aios-inference/target/release/examples/qwen4.exe';
const child = spawnSync(exe,['replay','models/qwen4-parts','output/qwen4-q8-v1','88',width,'output/qwen4-mtp-q8-v1'],{
  stdio:['pipe','inherit','inherit'],
  env:{...process.env,AIOS_Q4_THREADS:'8'},
  input:['trace',prompt.length,...prompt,...tokens].join(' ')+'\n'
});
if(child.error) throw child.error;
process.exitCode=child.status??1;
