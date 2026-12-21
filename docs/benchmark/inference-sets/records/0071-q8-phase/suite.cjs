// From repo root historical CPU match followed by new ABBA.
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
const quick='q8-k42fs96-quick-decode';
execFileSync(process.execPath,[root+'run.cjs',quick],{stdio:'inherit'});
const verification=JSON.parse(execFileSync(process.execPath,[root+'check.cjs',quick],{encoding:'utf8'}));
fs.writeFileSync(root+'quick.json',JSON.stringify(verification,null,2)+'\n',{flag:'wx'});
assert.ok(verification[0].coldJobs>0);
assert.deepEqual(transcript(quick),transcript('../0068-q8-cold/q8-bs96-quick-a'));
console.log('Historical CPU transcripts matched. Fused jobs:',verification[0].coldJobs);
const input=fs.readFileSync(root+'../../0071-phase71.tsv','utf8').trim().split(/\r?\n/);
assert.equal(input.length,33);
let extended=0;
const short=input.map((l,i)=>{
  if(!i)return l;
  const fields=l.split('\t');
  assert.equal(fields.length,7);
  fields[3]=fields[4]==='long' && extended++<4?'64':'16';
  return fields.join('\t');
}).join('\n')+'\n';
fs.writeFileSync(root+'mixed.tsv',short,{flag:'wx'});
const tags=['q8-k42s96-mixed-off1','q8-k42fs96-mixed-decode1','q8-k42fs96-mixed-decode2','q8-k42s96-mixed-off2'];
for(const [index,tag] of tags.entries()){
  execFileSync(process.execPath,[root+'run.cjs',tag],{stdio:'inherit'});
  const records=JSON.parse(execFileSync(process.execPath,[root+'check.cjs',...tags.slice(0,index+1)],{encoding:'utf8'}));
  fs.writeFileSync(root+'round'+(index+1)+'.json',JSON.stringify(records,null,2)+'\n',{flag:'wx'});
  const r=records.at(-1);
  console.log({tag,decode:r.decode,cpu:r.cpu,gpuWait:r.gpuWait,fused:r.coldJobs});
}

