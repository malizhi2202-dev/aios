// Summarize per precision and concurrency, preserving separate model/startup times.
// Run from the project root after all entries have completed.
const fs=require('node:fs'), assert=require('node:assert/strict'),{execFileSync}=require('node:child_process');
const dir=__dirname+'/', compare=dir+'../0063-lab-q8/check.cjs';
const groups={
  reply:['b-reply-a','h-reply-a','h-reply-b','b-reply-b'],
  short:['b-short-a','h-short-a','hp-short-a','b-short-b'],
  two:['b-two-a','h-two-a','b-two-b','h-two-b'],four:['b-four-a','h-four-a','b-four-b','h-four-b'],eight:['b-eight-a','h-eight-a','b-eight-b','h-eight-b']
};
const results={};
for(const [name,ids] of Object.entries(groups)){
  const ids2=ids.map(i=>'../0064-dx-q8/q8-'+i);
  const metrics=JSON.parse(execFileSync(process.execPath,[compare,...ids2],{encoding:'utf8'}));
  for(const m of metrics){
    const log=fs.readFileSync(dir+m.tag+'.txt','utf8');
    const number=key=>Number(log.match(new RegExp('\\b'+key+'=([.\\d]+)'))?.[1]||0);
    m.width=number('waves');
    m.loadMs=number('load_ms');
    m.gpuInitMs=number('init_ms');
    m.heads=number('heads');
    if(m.tag.includes('-h'))assert.ok(m.heads>0 && m.gpuInitMs>0);
    if(m.tag.includes('-hp-'))assert.ok(m.issued>0 && m.useful>0);
    assert.equal(m.requests,name==='reply'?2:32);
    assert.equal(m.diff.length,0);
    if(name!=='reply')assert.equal(m.gen,480);
    console.log(m.tag.split('/').at(-1),m.decode,m.full,m.median,m.wall,m.gpuInitMs,m.heads);
  }
  results[name]=metrics;
}
fs.writeFileSync(dir+'comparisons.json',JSON.stringify(results,null,2)+'\n');
