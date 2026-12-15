// Per boot, question order is sky then abstract. Stage 101 reports total cycles,
// 102 first/last token offsets, 110–117 worker statistics, 120–121 dispatch
// totals and timer frequency, 130 output IDs. Classic reports named fields.
const fs=require('fs'),assert=require('assert/strict');
const read=p=>fs.readFileSync(__dirname+'/records/'+p,'utf8').replaceAll('\r','');
const refs=Array.from(read('termt8.txt').matchAll(/^IDS (.*)$/gm),m=>JSON.parse(m[1]));
const med=a=>{const s=a.slice().sort((x,y)=>x-y);return (s[s.length>>1]+s[(s.length-1)>>1])/2};
const trials=[];
for(const label of ['a-desk','a-term','b-term','b-desk']){
 const s=read('cpu8-'+label+'.txt'),hz=+s.match(/Using (\d+) Hz/)[1];
 assert(s.includes('SHA256 PASS bytes=2497281120'));
 const desktop=label.endsWith('desk');
 assert(s.includes(desktop?'SMP ONLINE cpus=8 ':'TERMINAL READY cpus=8 '))
 assert(s.includes(desktop?'stage=140 count=1':'BENCH DONE'))
 const split=s.split(desktop?/AIOS QWEN stage=100 /:/CLOCK /).slice(1);
 assert.equal(split.length,8);
 split.forEach((row,i)=>{
  let elapsed,first,last,cores,par,ids,ui;
  if(desktop){
    const vals=Array.from(row.matchAll(/stage=(\d+) count=(\d+) value=(\d+)/g),m=>m.slice(1).map(Number));
    const pair=k=>vals.find(v=>v[0]==k).slice(1);
    elapsed=pair(101)[1];[first,last]=pair(102);cores=Array.from({length:8},(_,j)=>pair(110+j));par=[...pair(120),pair(121)[0]];ui=pair(121)[1];
    ids=vals.filter(v=>v[0]==130).map(v=>v[2]);assert.equal(ids.length,pair(101)[0]);
  }else{
    [elapsed,first,last]=row.split('\n')[0].split(' ').map(Number);
    cores=Array.from(row.matchAll(/^CORE (\d+) (\d+) (\d+)/gm),m=>m.slice(2).map(Number));
    par=row.match(/^PAR (.*)$/m)[1].split(' ').map(Number);ids=JSON.parse(row.match(/^IDS (.*)$/m)[1]);
  }
  assert(first>0 && first<last && last<=elapsed)
  assert.deepEqual(ids,refs[i]);
  assert.equal(cores.length,8);
  const [full,parallel,tail]=par;
  assert(cores.every(([n,t])=>n>=full&&full>0&&t>0&&t<elapsed));
  const x={label,trial:i>>1,q:i%2?'paper':'sky',hz,ui,elapsed,first,last,cores,par,ids,
   e2e:ids.length*hz/elapsed,decode:(ids.length-1)*hz/(last-first),ttft:1000*first/hz,
   jobs:cores[0][0],full,pFull:100*full/cores[0][0],pDispatch:100*parallel/elapsed,pTail:100*tail/elapsed,
   pMean:100*cores.reduce((sum,c)=>sum+c[1],0)/8/elapsed};
  cores.forEach((c,k)=>x['core'+k]=100*c[1]/elapsed);
  trials.push(x);
 });
}
const summary=[];
for(const name of ['desk','term'])for(const q of ['sky','paper']){
 const t=trials.filter(x=>x.label.endsWith(name)&&x.trial&&x.q===q);
 assert.equal(t.length,6);
 const o={name,q,n:t.length};
 for(const k of ['e2e','decode','ttft','jobs','full','pFull','pDispatch','pTail','pMean',...Array.from({length:8},(_,i)=>'core'+i)])o[k]=+med(t.map(x=>x[k])).toFixed(2);
 summary.push(o)
}
module.exports={summary,trials}
