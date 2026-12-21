// Verify both Qwen3 vocabularies separately and replay one text prompt per model.
const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync}=require('node:child_process');
const {files,tokenizer}=require('../../../../aios-inference-lab/ask.cjs');
const bank='docs/benchmark/inference-sets/';
const read=p=>fs.readFileSync(p,'utf8').trimEnd().split(/\r?\n/);
const questions=read(bank+'0054-gguf54.tsv').slice(1).map(l=>l.split('\t').at(-1));
const inputs=read(bank+'records/0054-gguf-resident/ids.tsv');
const dir=__dirname+'/';
const check=process.argv.includes('--check');
function compare(size,question,expected){
  const file=dir+size+'-text.txt';
  if(!check){
    const child=spawnSync(process.execPath,['aios-inference-lab/ask.cjs',size,question,'16'],{encoding:'utf8'});
    fs.writeFileSync(file,child.stdout+child.stderr,{flag:'wx'});
    assert.equal(child.status,0,child.stderr);
  }
  assert.equal(fs.readFileSync(file,'utf8').replace(/\r\n/g,'\n'),expected+'\n');
  console.log(size,'text matches the archived 16-token response');
}
for(const [name,file] of files){
  const t=tokenizer('models/'+file);
  assert.equal(questions.length,32);
  assert.deepEqual(questions.map(q=>t.prompt(q).join(' ')),inputs);
  const sample='中文 Mixed-case 123 + 😀';
  assert.equal(t.decode(t.prompt(sample).slice(3,-5)),sample);
  const id=name==='4B'?'4':'06';
  const ids=JSON.parse(read(dir+'final/'+id+'.txt')[0]).ids;
  compare(name,questions[0],t.decode(ids));
}
const q=read(bank+'records/0068-q8-cold/quick.tsv')[1].split('\t').at(-1);
const expected=JSON.parse(read(dir+'final/35.txt').find(s=>s.startsWith('{"text":'))).text;
compare('35B',q,expected);
