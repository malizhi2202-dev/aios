const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path');
const run=path.resolve('output',process.argv[2]||'ffn-cluster');
const read=f=>fs.readFileSync(path.join(run,f),'utf8').replace(/^\uFEFF/,'').trim();
const set=fs.readFileSync(read('set.txt'),'utf8').trim().split(/\r?\n/).slice(1).map(x=>x.split('\t'));
const files=fs.readdirSync(run).filter(f=>/^\d\d-.*\.txt$/.test(f)).sort();
const partial=process.argv.includes('--partial');
if(!partial)assert.equal(files.length,15);
const sizes=read('sizes.txt').split(/\r?\n/).map(x=>x.split(' ').map(Number));
const sum=a=>a.reduce((s,x)=>s+x,0);
const mean=a=>sum(a)/a.length;
const med=a=>{let b=[...a].sort((x,y)=>x-y);return (b[(b.length-1)>>1]+b[b.length>>1])/2};
const p95=a=>[...a].sort((x,y)=>x-y)[Math.ceil(a.length*.95)-1];
const fmt=x=>+x.toFixed(4);
const diff=(a,b)=>a.map((x,i)=>{
 const r=b[i];let j=0;
 while(j<Math.min(x.ids.length,r.ids.length)&&x.ids[j]===r.ids[j])j++;
 return j===x.ids.length&&j===r.ids.length&&x.stop===r.stop? -1:j;
});
const runs=files.map(file=>{
 const name=file.slice(3,-4);
 const lines=read(file).split(/\r?\n/);
 assert(lines[0].includes('exit=0'));
 const resources=Object.fromEntries([...lines[0].matchAll(/(peak|privatePeak|wall|cpu)=([\d.]+)/g)].map(m=>[m[1],+m[2]]));
 const rows=lines.filter(x=>x.startsWith('ROW\t')).map(l=>{
 const [,,batch,id,n,hit,stop,t,end,steps,positions,,a,b]=l.split('\t'),ids=JSON.parse(a),ts=JSON.parse(b);
 assert.equal(ts.length,ids.length);assert(ts.length>0);
 assert.equal(stop,ids.length===+set[id][3]?'limit':'eos');
 assert(+n+Number(set[id][3])<=128);
 return {id:+id,batch:+batch,n:+n,hit:+hit,stop,t:+t,end:+end,steps:+steps,positions:+positions,ids,first:ts[0]/1000,gaps:ts.slice(1).map((v,i)=>(v-ts[i])/1000)};
 });
 assert.equal(rows.length,33);assert.equal(rows[32].batch,11);
 const a=rows.slice(0,32);
 a.forEach((r,i)=>{assert.equal(r.id,i);assert.equal(+set[i][0]+1,r.batch);assert.equal(+set[i][1],r.id)});
 assert.equal(rows[32].id,1);
 assert.deepEqual(diff([rows[32]],[a[1]]),[-1]);
 const traffic=lines.filter(l=>l.startsWith('TRAFFIC ')).map(x=>x.split(' ').slice(1).map(Number));
 if(name!=='probe'){assert.equal(traffic.length,12);assert(lines.some(l=>l.includes('repacked_isa=avx512vnni')))}
 const groups=Array.from({length:10},(_,j)=>{
 const batch=j+1,items=a.filter(r=>r.batch===batch),{t,steps,positions}=items[0];
 const tok=sum(items.map(x=>x.ids.length)),blocks=traffic[batch]?.slice(1)||[0,0,0,0];
 if(name!=='probe'){
  const keep=sizes.map(r=>name==='safe'?r[0]:['fast','heat'].includes(name)?r[1]:9728);
  assert.equal(blocks[0],steps*sum(keep)/16*10*2368*2);
  assert.equal(blocks[1],steps*630374400);
  assert.equal(blocks[2],steps*557383680);
 }
 return {batch,width:items.length,t,steps,positions,tok,blocks};
 });
 const tokens=sum(groups.map(g=>g.tok)),micros=sum(groups.map(g=>g.t));
 const bytes=[0,1,2,3].map(i=>sum(groups.map(g=>g.blocks[i])));
 const count=sum(groups.map(g=>g.steps));
 const part={};
 for(const [key,subset] of [['miss',a.filter(r=>!r.hit)],['hit',a.filter(r=>r.hit)],['repeat',[rows[32]]]]){
  part[key+'N']=subset.length;
  if(subset.length){
   part[key+'First']=fmt(med(subset.map(r=>r.first)));
   part[key+'End']=fmt(med(subset.map(r=>r.end))/1000);
  }
 }
 for(const width of [1,2,4,8]){
  const b=groups.filter(g=>g.width===width);
  part['tps'+width]=fmt(sum(b.map(g=>g.tok))*1e6/sum(b.map(g=>g.t)));
 }
 for(const style of ['short','long','brief','medium']){
  const s=a.filter(r=>set[r.id][4]===style);
  part[style+'First']=fmt(med(s.map(r=>r.first)));
  part[style+'End']=fmt(med(s.map(r=>r.end))/1000);
 }
 return {file,name,rows,groups,values:{tokens,ms:micros/1000,tps:fmt(tokens*1e6/micros),first:fmt(med(a.map(r=>r.first))),p95:fmt(p95(a.map(r=>r.first))),gap95:fmt(p95(a.flatMap(r=>r.gaps))),count,gateMiB:fmt(bytes[0]/count/2**20),totalMiB:fmt(sum(bytes)/count/2**20),bytesPerToken:fmt(sum(bytes)/tokens/2**20),totalGiB:fmt(sum(bytes)/2**30),...resources,...part}};
});
const modes={};
for(let r of runs){
 assert.deepEqual(r.rows.map(x=>[x.id,x.n,x.hit]),runs[0].rows.map(x=>[x.id,x.n,x.hit]));
 const d=diff(r.rows,runs[0].rows);
 const changed=d.slice(0,32).flatMap((x,i)=>x<0?[]:[i]);
 const prior=modes[r.name]?.[0];
 if(prior)assert.deepEqual(diff(r.rows,prior.rows),Array(33).fill(-1));
 (modes[r.name]??=[]).push(r);
 r.deltas=d;r.changed=changed;
 console.log(r.file,JSON.stringify([r.values.tokens,r.values.tps,r.values.first,r.values.gateMiB,r.values.totalMiB,r.values.bytesPerToken,changed.length,d.slice(0,32).filter(x=>x===0).length]));
}
for(const [a,b] of [['base','probe'],['base','full'],['safe','safe_mask'],['fast','mask']]){
 if(modes[a]&&modes[b]){
   assert.deepEqual(diff(modes[a][0].rows,modes[b][0].rows),Array(33).fill(-1));
   assert.deepEqual(modes[a][0].groups.map(g=>g.steps),modes[b][0].groups.map(g=>g.steps));
 }
}
if(!partial){
 const final={};
 for(let [key,list] of Object.entries(modes)){
  if(key==='probe')continue;
  assert.equal(list.length,2);
  final[key]={...Object.fromEntries(Object.keys(list[0].values).map(k=>[k,fmt(mean(list.map(r=>r.values[k])))])),changed:list[0].changed,firstChanged:list[0].deltas.slice(0,32).filter(x=>x===0).length};
 }
 const gains={};
 for(let [x,y] of [['full','base'],['safe','base'],['safe','safe_mask'],['fast','base'],['fast','mask'],['fast','heat']]){
  const gain=(a,b)=>fmt((a/b-1)*100);
  gains[x+'/'+y]={tps:gain(final[x].tps,final[y].tps),pairs:modes[x].map((r,i)=>gain(r.values.tps,modes[y][i].values.tps)),step:gain(final[x].totalMiB,final[y].totalMiB),perToken:gain(final[x].bytesPerToken,final[y].bytesPerToken)};
 }
 console.log(gains);
 fs.writeFileSync(run+'/results.json',JSON.stringify({final,gains,runs:runs.map(({rows,...rest})=>rest)},null,2));
}
