// Stale configuration must fail before loading any expert weights.
const assert = require('node:assert/strict');
const { spawnSync } = require('node:child_process');
const env = Object.fromEntries(Object.entries(process.env).filter(([k]) => !k.startsWith('AIOS_')));
const exe = 'output/aios-lab/release/aios-lab.exe';
const args = ['waves','models/qwen4-parts','output/qwen4-q8-v1','96','2'];
for (const [key,value] of [
  ['AIOS_LAB_Q8_TOGETHER','auto'],
  ['AIOS_LAB_Q8_TAIL_THREADS','8'],
  ['AIOS_LAB_Q8_LRU_PLAN','docs/benchmark/inference-sets/records/0100-q8-slots/slots.plan'],
]) {
  const r = spawnSync(exe,args,{env:{...env,[key]:value}, input:'',encoding:'utf8',windowsHide:true});
  console.log(JSON.stringify({exe,args,key,value,status:r.status,stdout:r.stdout,stderr:r.stderr}));
  assert(r.status > 0 && r.stderr.includes(key+' setting retired in 0101'));
  assert(!/hot_k=|waves=|requested_slots=/.test(r.stdout+r.stderr));
}
