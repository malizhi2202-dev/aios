const fs=require('fs'),assert=require('node:assert/strict');
const root='output/cpu-ffn/';
assert(!fs.existsSync(root+'flow'));
fs.cpSync(root+'fast',root+'flow',{recursive:true});
const p=root+'flow/src/service.rs';
let s=fs.readFileSync(p,'utf8').replaceAll('\r\n','\n');
const key='        let takes = input_plan(\n';
assert.equal(s.split(key).length,2);
// Use the three-tile mixed path only at a full narrow CPU batch.
// Preserve at least one position per decoder, then spend spare work on
// prompts. Do not shrink initial all-prefill or any wider service.
s=s.replace(key,[
'        let mixed_eight = self.adaptive_prefill && WIDTH==64 && self.decode_cap==B',
'            && active==B && !backend.device_prefill()',
'            && self.slots.iter().flatten().any(|r|r.len>r.prompt_len);',
'        let prompt_budget = if mixed_eight { (3*B).min(WIDTH-lead) }else{ WIDTH-lead };',
key].join('\n')).replace('            WIDTH - lead,\n            active,','            prompt_budget,\n            active,')
.replace('self.adaptive_prefill && (active > 48','mixed_eight || self.adaptive_prefill && (active > 48');
assert(s.includes('prompt_budget,')&&s.includes('mixed_eight ||'));
fs.writeFileSync(p,s);
