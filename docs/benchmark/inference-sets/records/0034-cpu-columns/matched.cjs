// Compare matching decode calls only, never after a divergent prefix.
const fs = require('node:fs');
const assert = require('node:assert/strict');
function parse(name){
  const rows=[];
  let row;
  for(const line of fs.readFileSync(__dirname+'/'+name+'.txt','utf8').trim().split(/\r?\n/)){
    if(line.startsWith('request=')){
      row={request:line,steps:[],ids:JSON.parse(line.split(' ids=')[1])};
    }else if(line.startsWith('pos=')){
      const step=Object.fromEntries([...line.matchAll(/(\w+)=([^ ]+)/g)].map(([,k,v])=>[k,isNaN(+v)?v:+v]));
      assert.equal(step.pos,row.steps.length);
      row.steps.push(step);
    }else if(line.startsWith('done=')){
      row.tokens=JSON.parse(line.split(' tokens=')[1]);
      rows.push(row);
      row=null;
    }
  }
  assert(!row && rows.length);
  return rows;
}
const [a,b]=process.argv.slice(2).map(parse);
assert.equal(a.length,b.length);
const pairs=[];
let exact=0,available=0;
for (let i=0;i<a.length;i++){
  const from=a[i], to=b[i];
  assert.equal(from.request,to.request);
  let prefix=0;
  while(prefix<from.tokens.length && from.tokens[prefix]===to.tokens[prefix]) prefix++;
  if(prefix===from.tokens.length && prefix===to.tokens.length) exact++;
  for(let pos=from.ids.length;pos<from.ids.length+prefix-1;pos++) {
    const p=from.steps[pos], q=to.steps[pos];
    if(p.bonus || q.bonus) continue;
    available++;
    if(!['policy','attempted','accepted','shared','misses','guesses','correct','lookahead'].every(k=>p[k]===q[k])) continue;
    if(pos+p.accepted>=from.ids.length+prefix-1)continue;
    pairs.push([p,q]);
  }
}
function summarize(list) {
  if(!list.length)return null;
  const mean=(side,key)=>list.reduce((sum,v)=>sum+v[side][key],0)/list.length;
  const times=[0,1].map(side=>({step:mean(side,'ms'),moe:mean(side,'moe_ms'),wait:mean(side,'wait_ms')}));
  return {calls:list.length,times,faster:list.filter(([p,q])=>q.ms<p.ms).length};
}
console.log(JSON.stringify({questions:a.length,exact,available,all:summarize(pairs),single:summarize(pairs.filter(([p])=>p.attempted===0)),multi:summarize(pairs.filter(([p])=>p.attempted>0))},(_,v)=>typeof v==='number'?+v.toFixed(5):v,2));
