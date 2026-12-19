const fs=require('node:fs'),assert=require('node:assert/strict');
const rows=[];
for(const size of ['06','4']){
 let gold;
 for(const pre of [0,1]){
  const file=__dirname+'/'+size+'-'+pre+'.txt';
  if(!fs.existsSync(file))continue;
  const s=fs.readFileSync(file,'utf8');
  const ready=s.match(/^ready pid=(\d+) preload=(\w+) seconds=([\d.]+)/m);
  if(!ready)continue;
  assert.equal(+pre,Number(ready[2]==='true'));
  const pages=[...s.matchAll(/^pages pid=(\d+) role=(\w+) valid=(\d+) total=(\d+)/gm)];
  assert(pages.every(m=>m[1]===ready[1]));
  const results=[...s.matchAll(/^result mode=(\w+) seconds=([\d.]+) ids=(\[.*\])/gm)];
  const target=pages.filter(m=>m[2]==='target'), draft=pages.filter(m=>m[2]==='draft');
  console.log(size,pre,'pid',ready[1],'load',ready[3],'samples',target.length,'resident',target.at(-1)?.slice(3));
  let k=0,p=0;
  for(const width of [1,2,4,8]){
   if(results.length<k+96/width||target.length<=p+3)break;
   const passes=[];
   for(let i=0;i<3;i++){
    const a=results.slice(k,k+=32/width);
    const seconds=a.reduce((v,m)=>v+Number(m[2]),0);
    const ids=a.flatMap(m=>{
      assert.equal(m[1],width>1?'batch':size==='4'?'draft':'spec');
      const ids=JSON.parse(m[3]);assert.equal(ids.length,width);return ids;
    });
    assert(ids.every(x=>x.length===16));
    gold??=ids;
    const diff=ids.flatMap((x,j)=>x.some((v,i)=>v!==gold[j][i])?[j]:[]);
    p++;
    const ratio=m=>+m[3]/m[4];
    passes.push({seconds,tps:512/seconds,diff,target:ratio(target[p]),draft:size==='4'?ratio(draft[p]):null});
   }
   const tps=1024/(passes[1].seconds+passes[2].seconds);
   console.log(width,tps.toFixed(2),passes.map(x=>x.diff.length));
   rows.push({size,pre,width,tps,passes});
  }
 }
}
if(rows.length===16)fs.writeFileSync(__dirname+'/summary.json',JSON.stringify(rows,null,2)+'\n');
