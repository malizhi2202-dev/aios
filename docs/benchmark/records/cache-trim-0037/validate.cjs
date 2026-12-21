// From repo root. Fixed 0065 inputs and archived full-weight runs, no timing claims.
const fs = require('node:fs'), path = require('node:path'), assert = require('node:assert/strict');
const {spawnSync} = require('node:child_process');
const base='docs/benchmark/inference-sets/records/0065-lab-formats';
const dir='output/cpu-0037/residual-trim-check';
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
function parse(lines,width){
  const pick=prefix=>lines.filter(l=>l.startsWith(prefix));
  const status=JSON.parse(lines.at(-1));
  assert.equal(status.code,0);
  assert.match(pick('waves=')[0],new RegExp('^waves='+width+' weights=All wfmt=Q8 threads=8 cap=88 residual=true prefix=16 .*mtp=true .*joint=true'));
  assert.match(pick('dx12_mode=')[0],/^dx12_mode=head /);
  assert.equal(pick('wave=').length,32/width);
  const inputs=pick('request=');
  const outputs=pick('done=').map(l=>{
    const m=l.match(/^done=(\d+) input=(\d+) output=(\d+) stop=(\w+) .* tokens=(\[.*\])$/);
    assert.ok(m);
    const ids=JSON.parse(m[5]);
    assert.equal(ids.length,+m[3]);
    return {id:+m[1],input:+m[2],stop:m[4],ids};
  });
  assert.equal(inputs.length,32);
  assert.equal(outputs.length,32);
  return {inputs,outputs};
}
for(const width of [1,8]){
 const tag=width===1?'mix-h-short':'mix-h-eight';
 const before=read(base+'/'+tag+'.txt');
 const {opts}=JSON.parse(before[0]);
 assert.equal(opts.AIOS_QWEN4_EXE,'output/35-lab-dx/release/qwen4-lab.exe');
 assert.equal(opts.AIOS_CPU_RESIDUAL_DIR,'output/cpu-0037/residual');
 const expected=parse(before,width);
 const args=['tools/qwen4-cpu.cjs','--set='+base+'/short.tsv','16','88'];
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.toUpperCase().startsWith('AIOS_')));
 opts.AIOS_CPU_RESIDUAL_DIR=dir;
 const file=path.join(__dirname,'trim-'+width+'.txt');
 const fd=fs.openSync(file,'wx');
 fs.writeSync(fd,JSON.stringify({opts,args})+'\n');
 const result=spawnSync(process.execPath,args,{stdio:['ignore',fd,fd],env:{...env,...opts}});
 fs.writeSync(fd,JSON.stringify({code:result.status,signal:result.signal})+'\n');
 fs.closeSync(fd);
 const actual=parse(read(file),width);
 assert.deepEqual(actual,expected);
 console.log(JSON.stringify({width,matched:actual.outputs.length,tokens:actual.outputs.reduce((n,x)=>n+x.ids.length,0)}));
}
