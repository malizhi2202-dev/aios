// Run from the repository root after building both examples.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const {spawnSync} = require('node:child_process');
const bin = 'output/resident-auto/release/examples/';
const logs = __dirname + '/final';
fs.mkdirSync(logs, {recursive:true});
const input = '中国的首都是哪里？\n2+3等于几？\n/exit\n';
for (const size of ['4B', '0.6B', '35B']) {
  const big = size === '35B';
  const args = big ? ['tools/qwen4-resident.cjs', '8'] : ['tools/qwen3-resident.cjs', size, '8'];
  let expected;
  for (const mode of ['auto','limited','off']) {
    const env = {...process.env, AIOS_GUIDE_EXE:bin+'guide.exe', AIOS_QWEN4_EXE:bin+'qwen4.exe'};
    for (const key of ['AIOS_CPU_RESERVE_MIB','AIOS_Q4_PRELOAD','AIOS_GGUF_PRELOAD']) delete env[key];
    if (mode === 'limited') env.AIOS_CPU_RESERVE_MIB = '65536';
    if (mode === 'off') env[big?'AIOS_Q4_PRELOAD':'AIOS_GGUF_PRELOAD'] = 'off';
    const r = spawnSync(process.execPath,args,{input,encoding:'utf8',env,timeout:180000});
    fs.writeFileSync(logs+'/'+size+'-'+mode+'.json',JSON.stringify({input,args,status:r.status,stdout:r.stdout,stderr:r.stderr},null,2),{flag:'wx'});
    console.log(size,mode,r.status,r.stderr.slice(0,290),r.stdout);
    assert.equal(r.status,0);
    assert.equal((r.stderr.match(/(?:ready|preload_ready) pid=/g)||[]).length,1);
    if (mode === 'limited') assert.match(r.stderr,/preload_policy=demand/);
    if (mode === 'off') assert.doesNotMatch(r.stderr,/preload_policy=/);
    if (mode === 'auto') assert.match(r.stderr,/preload_policy=(warm|demand)/);
    assert.ok(r.stdout.trim().split('\n').length>=2);
    expected ??= r.stdout;
    assert.equal(r.stdout,expected);
  }
}
