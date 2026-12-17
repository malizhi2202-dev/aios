const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const folder=process.argv[2]||'docs/benchmark/records/cpu-main-replay-20261217';
const get=name=>fs.readFileSync(folder+'/'+name,'utf8').trim().replaceAll('\r\n','\n');
const partial=process.argv.includes('--partial');
const main=JSON.parse(get('baseline.json'));
function sha(f){return crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');}
assert.equal(sha('docs/benchmark/results.json'),main.results);
const {runs,summaries}=require('../../docs/benchmark/results.json');
const history=runs.filter(r=>r.backend==='cpu');
const median=values=>{const a=values.slice().sort((a,b)=>a-b);return (a[(a.length-1)>>1]+a[a.length>>1])/2;};
const percent=(v,b)=>100*(v/b-1);
const readCells=get('replay.tsv').split(/^CELL /m).slice(1);
const output={base:main.commit,matched:0,warm:0,tokenChecks:0,cells:[]};
for(const [j,cell] of readCells.entries()){
 const lines=cell.trim().split('\n');
 const [n,w]=lines.shift().split(' ').map(Number);
 assert.deepEqual([n,w],[[1,8],[2,8],[4,8],[8,8],[8,16],[48,48],[64,64]][j]);
 if(partial&&lines.length<4*(n===1?2:n))break;
 assert.equal(lines.length,4*(n===1?2:n));
 const rows=lines.map(l=>{
  const v=l.split('\t');assert.equal(v.length,15);
  const [size,r,idx,us,input,cpu,gpu,forwards,accepted]=v.slice(2,11).map(Number);
  assert.equal(size,n);assert(cpu>0&&gpu===0);
  const ids=JSON.parse(v[11]),ts=JSON.parse(v[12]);
  const gold=history.find(q=>q.n===Math.min(n,8)&&q.r===r&&q.idx===idx%8);
  assert(gold);assert.equal(v[13],gold.q);assert.deepEqual(ids,gold.ids);
  assert.equal(input,gold.input*Math.max(1,n/8));
  assert.equal(ts.length,ids.length);
  assert(ts[0]>0&&ts.every((t,k)=>t<=us&&(!k||t>=ts[k-1])));
  if(r){output.matched++;output.tokenChecks+=ids.length;}else output.warm++;
  return {r,idx,us,forwards,accepted,ts,ids};
 });
 for(const offset of n===1?[0,1]:[-1]){
  const ref=summaries.find(x=>x.backend==='cpu'&&x.n===Math.min(n,8)&&x.idx===offset);
  const filter=x=>x.r>0&&(offset===-1||x.idx===offset);
  const old=history.filter(x=>x.n===ref.n&&filter(x)),now=rows.filter(filter);
  const oldRates=[1,2,3].map(r=>{
   const batch=old.filter(t=>t.r===r);
   assert.equal(batch.length,ref.n);
   return batch.reduce((sum,t)=>sum+t.ids.length,0)*1e6/batch[0].us;
  });
  assert.equal(+median(oldRates).toFixed(3),ref.tps);
  const trials=[1,2,3].map(r=>{
   const b=now.filter(t=>t.r===r);assert.equal(b.length,n);
   assert.equal(new Set(b.map(t=>t.us)).size,1);
   assert.equal(new Set(b.map(t=>t.idx)).size,n);
   const tokens=b.reduce((t,q)=>t+q.ids.length,0);
   assert.equal(tokens,ref.tokens*Math.max(1,n/8));
   return {tps:tokens*1e6/b[0].us,us:b[0].us,f:b[0].forwards,accepted:b[0].accepted,tokens};
  });
  const tps=median(trials.map(q=>q.tps)),f=median(trials.map(q=>q.f));
  const oldF=median(old.map(q=>q.forwards));
  const x={n,w,offset,baseN:ref.n,old:ref.tps,tps,gain:percent(tps,ref.tps),oldF,f,
    oldTTFT:ref.ttft,ttft:median(now.map(t=>t.ts[0]/1000)),
    oldDecode:ref.decode,decode:median(now.map(t=>(t.ids.length-1)*1e6/(t.ts.at(-1)-t.ts[0]))),
    normalizedOldF:oldF*Math.max(1,n/8),trials};
  output.cells.push(x);
  console.log([n,w,offset,ref.tps,tps.toFixed(3),x.gain.toFixed(2),oldF,f,x.ttft.toFixed(1),trials.map(z=>z.tps.toFixed(2)).join('/')].join(' '));
 }
}
console.log('matched',output.matched,'tokens',output.tokenChecks,'warm',output.warm);
if(!partial){
 assert.equal(output.cells.length,8);
 assert.equal(output.matched,408);assert.equal(output.warm,136);
 assert(get('timing.txt').includes('exit=0'));
 const runtime=get('runtime.log');
 for(const marker of ['cpu_threads=12 small_batch_cap=8 caller_pinned=true','repacked_isa=avx512vnni cpu_forecast=3','repacked_bytes: 2545867520','gpu_rows: 0'])assert(runtime.includes(marker));
 if(process.argv.includes('--save'))fs.writeFileSync(folder+'/summary.json',JSON.stringify(output,null,2)+'\n',{flag:'wx'});
 assert.deepEqual(output,JSON.parse(get('summary.json')));
}
