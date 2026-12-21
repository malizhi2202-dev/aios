const fs=require('node:fs'),assert=require('node:assert/strict'),{execFileSync}=require('node:child_process');
const dir=__dirname+'/',tag='q8-k42rxs96-mixed-replay';
if(!process.argv.includes('--check'))execFileSync(process.execPath,[dir+'run.cjs',tag],{stdio:'inherit'});
const checked=JSON.parse(execFileSync(process.execPath,[dir+'check.cjs',tag],{encoding:'utf8'}))[0];
const read=f=>fs.readFileSync(dir+f,'utf8');
const output=name=>read(name+'.txt').split(/\r?\n/).filter(l=>/^(request|done)=/.test(l)).map(l=>l.replace(/ ttft=\S+ total=\S+ /,' '));
const old='../0081-q8-combined/';
const ref=JSON.parse(read(old+'round8.json'))[3];
assert.equal(ref.tag,'q8-k42rxs96-mixed-both1');
assert.deepEqual(output(tag),output(old+ref.tag));
for(const key of ['attempted','accepted','misses','routed','all','gen','bytes','gpuVectors'])assert.deepEqual(checked[key],ref[key]);
const shape=t=>read(t+'.txt').split(/\r?\n/).filter(l=>l.startsWith('wave=')).map(l=>Array.from(l.matchAll(/\(([\d.]+), 1, (\d+), (\d+)\)/g),m=>m.slice(2)));
assert.deepEqual(shape(tag),shape(old+ref.tag));
for(const [i,r] of checked.rows.entries())for(const key of ['id','gen','limit','gen_hits','pre_hits','gen_miss','pre_miss'])
  assert.equal(r[key],ref.rows[i][key]);
if(process.argv.includes('--check'))assert.deepEqual(checked,JSON.parse(read('replay.json')));
else fs.writeFileSync(dir+'replay.json',JSON.stringify(checked,null,2)+'\n',{flag:'wx'});
console.log('32 replay requests identical to 0081 E1, including all steps and cache counts',checked.rows[29].gen_ple);