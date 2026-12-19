// Manual held-out exact answers, fixed before the quality runs. No partial credit.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const expected = ["943","小齐","16:22","5","B06","bd","绿","3","3,7","3990","否","周一","45","since","96","不能"];
const read = path => fs.readFileSync(__dirname+'/'+path,'utf8').trim();
const names = ['control','guided','fixed'];
const questions = read('quality.tsv').split(/\r?\n/).slice(1).map(row=>row.split('\t')[6]);
const normalize = s => s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
const seen = new Set();
const bank = __dirname+'/../..';
for(const file of fs.readdirSync(bank).filter(f=>f.endsWith('.tsv'))) {
  for (const line of fs.readFileSync(bank+'/'+file,'utf8').trim().split(/\r?\n/).slice(1))
    seen.add(normalize(line.split('\t').at(-1)));
}
assert.equal(questions.length,expected.length);
for(const q of questions) {
  assert(!seen.has(normalize(q)));
  seen.add(normalize(q));
}
if(process.argv.includes('--check')) {
  console.log('Unique prompts verified:',questions.length);
  process.exit();
}
const results=names.map(name=>JSON.parse(read('check-'+name+'.json')).requests);
const rows=questions.map((prompt,i)=>{
  const row={id:i,prompt,expected:expected[i]};
  for(const [j,name] of names.entries()){
    const r=results[j][i];
    assert.equal(r.prompt,prompt);
    const answer=r.text.replace(/<\|(?:im_end|endoftext)\|>$/,'').trim();
    row[name]={answer,stop:r.stop,ok:answer===expected[i]};
  }
  return row;
});
const summary=Object.fromEntries(names.map(n=>[n,{
  correct: rows.filter(r=>r[n].ok).length,
  truncated: rows.filter(r=>r[n].stop==='limit').length,
  losses: rows.filter(r=>r.control.ok&&!r[n].ok).map(r=>r.id),
  gains: rows.filter(r=>!r.control.ok&&r[n].ok).map(r=>r.id)
}]));
console.log(JSON.stringify({summary,rows},null,2));
