const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve('output',process.argv[2]||'hidden-backends-v1')+'/cpu';
const read=f=>fs.readFileSync(root+'/'+f,'utf8').trim().split(/\r?\n/);
const data=read('paired.log'),refs=[read('00-base.txt'),read('01-adaptive.txt')];
assert(data[0].includes('exit=0'));
let current=-1;
const logs=[[],[]],orders={};
for(const l of data){
 if(l.startsWith('ARM ')){
  const [,a,r,b]=l.split(' ');current=+a;
  (orders[r+'-'+b]??=[]).push(current);
 }
 if(l.startsWith('ROW\t')||l.startsWith('TRACE '))logs[current].push(l);
}
for(const [i,a] of logs.entries()){
 const shape=x=>x.filter(l=>l.startsWith('ROW\t')).map(l=>l.split('\t').filter((_,j)=>![7,8,13,14].includes(j)));
 const trace=x=>x.filter(l=>l.startsWith('TRACE ')).map(l=>[l.split(' [')[0],JSON.parse(l.slice(l.indexOf('['))).filter((_,j)=>j!==13&&j!==14)]);
 assert.equal(shape(a).length,66);assert.deepEqual(shape(a),shape(refs[i]));
 assert.deepEqual(trace(a),trace(refs[i]));
}
const stats={};
for(const [r,k] of ['mixed','solo'].entries()){
 const n=r?32:10;
 const groups=logs.map(a=>a.filter(l=>l.startsWith('ROW\t'+r+'\t')).slice(0,32).map(l=>l.split('\t')));
 const rows=Array.from({length:n},(_,i)=>{
  const b=i+1,seq=orders[r+'-'+b];
  assert.deepEqual(seq,[seq[0],1-seq[0]]);
  const [x,y]=groups.map(g=>g.filter(q=>+q[2]===b));
  return {batch:b,first:seq[0],tokens:x.reduce((a,v)=>a+JSON.parse(v[12]).length,0),baseUs:+x[0][7],adaptiveUs:+y[0][7]};
 });
 const totals=rows=>{
  const s=f=>rows.reduce((a,v)=>a+v[f],0);
  const speed=f=>s('tokens')*1e6/s(f);
  return {base:speed('baseUs'),adaptive:speed('adaptiveUs'),gain:100*(s('baseUs')/s('adaptiveUs')-1),faster:rows.filter(v=>v.baseUs>v.adaptiveUs).length,count:rows.length};
 };
 const all=totals(rows),ab=totals(rows.filter(v=>!v.first)),ba=totals(rows.filter(v=>v.first));
 assert.equal(ab.count,ba.count);
 const latency=groups.map(g=>{
  const t=g.map(x=>JSON.parse(x[13]));
  const gap=t.flatMap(x=>x.slice(1).map((v,i)=>(v-x[i])/1000)).sort((a,b)=>a-b);
  const first=t.map(x=>x[0]/1000).sort((a,b)=>a-b);
  return {firstMs:(first[15]+first[16])/2,p95GapMs:gap[Math.ceil(gap.length*.95)-1]};
 });
 stats[k]={all,ab,ba,latency,rows};console.log(k,all,'AB gain',ab.gain,'BA gain',ba.gain,latency);
}
fs.writeFileSync(root+'/paired.json',JSON.stringify(stats,null,2)+'\n');
