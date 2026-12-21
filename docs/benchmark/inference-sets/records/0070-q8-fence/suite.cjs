// From repo root after the historical four-request verification run.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const root = __dirname+'/';
function transcript(file) {
  const rows = fs.readFileSync(root+file+'.txt','utf8').split(/\r?\n/);
  const requests = rows.filter(l=>l.startsWith('request='));
  const results = rows.filter(l=>l.startsWith('done='))
    .map(l=>l.replace(/ ttft=\S+ total=\S+ /,' '));
  assert.equal(requests.length,4);
  assert.equal(results.length,4);
  return {requests,results};
}
const verification = JSON.parse(fs.readFileSync(root+'quick.json','utf8'));
assert.ok(verification[0].ready>0);
assert.deepEqual(transcript('q8-v42s96-quick-poll'),transcript('../0068-q8-cold/q8-bs96-quick-a'));
console.log('Historical CPU transcripts matched. Polls completed:',verification[0].ready);
const input=fs.readFileSync(root+'../../0070-fence70.tsv','utf8').trim().split(/\r?\n/);
assert.equal(input.length,33);
const short=input.map((l,i)=>{
  if(!i)return l;
  const fields=l.split('\t');
  assert.equal(fields.length,7);
  fields[3]='16';
  return fields.join('\t');
}).join('\n')+'\n';
fs.writeFileSync(root+'short.tsv',short,{flag:'wx'});
const tags=['event1','poll1','poll2','event2'].map(s=>'q8-k42s96-short-'+s);
for(const [index,tag] of tags.entries()){
  execFileSync(process.execPath,[root+'run.cjs',tag],{stdio:'inherit'});
  const records=JSON.parse(execFileSync(process.execPath,[root+'check.cjs',...tags.slice(0,index+1)],{encoding:'utf8'}));
  fs.writeFileSync(root+'round'+(index+1)+'.json',JSON.stringify(records,null,2)+'\n',{flag:'wx'});
  const r=records.at(-1);
  console.log({tag,decode:r.decode,cpu:r.cpu,gpuWait:r.gpuWait,ready:r.ready});
}
