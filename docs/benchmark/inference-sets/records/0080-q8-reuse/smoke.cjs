const fs=require('node:fs'),assert=require('node:assert/strict'),{execFileSync}=require('node:child_process');
const dir=__dirname+'/',tags=['q8-k42rs96-quick-recycle','q8-k42xs96-quick-quad'];
for(const tag of tags){
execFileSync(process.execPath,[dir+'run.cjs',tag],{stdio:'inherit'});
const checked=execFileSync(process.execPath,[dir+'check.cjs',tag],{encoding:'utf8'});
const outputs=t=>fs.readFileSync(dir+t+'.txt','utf8').split(/\r?\n/).filter(l=>/^(request|done)=/.test(l)).map(l=>l.replace(/ ttft=\S+ total=\S+ /,' '));
const ref=outputs('../0068-q8-cold/q8-v42fs96-quick-a');
assert.equal(ref.length,8);
assert.deepEqual(outputs(tag),ref);
fs.writeFileSync(dir+tag+'.json',checked,{flag:'wx'});
console.log('4 requests matched 0068, including stop reasons and token sequences');

}
