const fs=require('fs'),assert=require('assert/strict');
const root=process.argv[2]||'docs/benchmark/inference-sets/records/0020-cpu-share';
const read=f=>fs.readFileSync(root+'/'+f,'utf8').trim().replaceAll('\r\n','\n');
const cases=['confirm/elastic','tile-audit/tile'];
const result=[];
const sum=a=>a.reduce((s,x)=>s+x,0);
for(const prefix of cases){
 const times=read(prefix+'.err').split('\n').filter(l=>l.startsWith('TILE_USING_NS')).map(l=>l.split(' ').slice(1));
 const log=read(prefix+'.log').split(/^END$/m).slice(0,-1);
 const summary=[];
 for(const block of log){
  const lines=block.trim().split('\n');
  const tag=lines.find(l=>l.startsWith('CASE')).split('\t')[1];
  const [count,heads,saved]=lines.find(l=>l.startsWith('TILES')).split('\t').slice(1).map(Number);
  if(!count)continue;
  const batch=times.splice(0,count);
  assert.equal(sum(batch.map(a=>+a[0])),heads);
  assert.equal(sum(batch.map(a=>Math.ceil(+a[0]/8)-1)),saved);
  const rows=lines.filter(l=>l.startsWith('ROW')).map(l=>{const x=l.split('\t');return [...x.slice(1,5),...x.slice(7,9),x[10]]});
  const m=JSON.parse(lines.find(l=>l.startsWith('MATRIX')).split('\t')[1]);
  summary.push([tag,rows,m]);
  for(const order of ['all','true','false']){
   const runs=batch.filter(x=>order==='all'||order===x[1]);
   const prior=sum(runs.map(x=>Number(x[2])))/1e6,now=sum(runs.map(x=>Number(x[3])))/1e6;
   console.log(prefix,tag,order,runs.length,heads,saved,prior.toFixed(2),now.toFixed(2),((now/prior-1)*100).toFixed(2)+'%');
  }
 }
 assert.equal(times.length,0);assert.equal(summary.length,2);
 result.push(JSON.stringify(summary));
}
assert(result[0]===result[1],'different outputs or counts');
