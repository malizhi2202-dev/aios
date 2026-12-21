// Descriptive breakdown only. Each prompt is repeated four times per mode.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const read = f => fs.readFileSync(__dirname + '/' + f, 'utf8');
const runs = JSON.parse(read('round8.json'));
const all = JSON.parse(read('all.json'));
assert.deepEqual(runs.map(x=>x.tag), all.trials.map(x=>x.tag));
const prompts = read('mixed.tsv').trim().split(/\r?\n/).slice(1).map(line=>line.split('\t'));
const lengths = r => Array.from(read(r.tag+'.txt').matchAll(/^done=(\d+) input=(\d+)/gm),
  ([,id,len],i)=>{ assert.equal(+id,i); return +len; });
const inputs = lengths(runs[0]);
assert.equal(inputs.length,32);
for(const r of runs) assert.deepEqual(lengths(r),inputs);
const sum = (rows,key) => rows.reduce((n,r)=>n+r[key],0);
const round = n=>+n.toFixed(5);
const pct = (a,b)=>round(100*(b/a-1));
const summarize = (ids,enabled)=>{
  const trials = runs.filter(r=>!!r.policy===enabled);
  assert.equal(trials.length,4);
  const rows = trials.flatMap(t=>ids.map(i=>t.rows[i]));
  const tokens = sum(rows,'gen'), dt=sum(rows,'dt'), ttft=sum(rows,'first');
  return {genPerTrial:tokens/4, decode:round(tokens/dt), withInput:round((tokens+rows.length)/(dt+ttft)),
    ttftMean:round(ttft/rows.length), coldWaitMs:round(sum(rows,'gen_wait')/tokens),
    hotWaitMs:round(sum(rows,'gen_hot')/tokens), moeMs:round(sum(rows,'gen_moe')/tokens),
    preMiss:sum(rows,'pre_miss')/4, genMiss:sum(rows,'gen_miss')/4};
};
function compare(ids) {
  const a=summarize(ids,false),b=summarize(ids,true);
  return {requests:ids.length,base:a,stage:b,decodePct:pct(a.decode,b.decode),
    ttftPct:pct(a.ttftMean,b.ttftMean),withInputPct:pct(a.withInput,b.withInput)};
}
const ids=inputs.map((_,i)=>i);
const each=ids.map(i=>({id:i,input:inputs[i],style:prompts[i][4],scene:prompts[i][5],...compare([i])}));
const tally=fn=>each.filter(fn).length;
const groups={first:compare([0]),rest:compare(ids.slice(1)),all:compare(ids)};
for (const style of new Set(each.map(x=>x.style)))
  groups[style]=compare(ids.filter(i=>each[i].style===style));
assert.equal(groups.all.base.decode,all.off.overall.decode);
assert.equal(groups.all.stage.decode,all.candidate.overall.decode);
console.log(JSON.stringify({faster:tally(x=>x.decodePct>0),lowerTTFT:tally(x=>x.ttftPct<0),
  fewerGenMiss:tally(x=>x.stage.genMiss<x.base.genMiss),sameGenMiss:tally(x=>x.stage.genMiss===x.base.genMiss),
  fewerPreMiss:tally(x=>x.stage.preMiss<x.base.preMiss),groups,each},null,2));
