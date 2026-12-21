const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync}=require('node:child_process');
const d=__dirname+'/',bank=d+'../../',read=f=>fs.readFileSync(f,'utf8').trimEnd().split(/\r?\n/);
const check=process.argv.includes('--check');
const prev=d+'../0084-q8-overlap/',cfg=JSON.parse(read(prev+'q8-k42s96-mixed-base1.txt')[0]);
const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
const [header,...rows]=read(bank+'0085-kv85.tsv');
assert.equal(rows.length,32);
const mixed=[header,...rows.map(l=>{const a=l.split('\t');a[3]=a[4]==='long'?'64':'16';return a.join('\t')})];
assert.equal(mixed.filter(l=>l.includes('\t64\t')).length,8);
if(!check)fs.writeFileSync(d+'mixed.tsv',mixed.join('\n')+'\n',{flag:'wx'});
assert.deepEqual(read(d+'mixed.tsv'),mixed);
const val=(l,k)=>+l.match(new RegExp('\\b'+k+'=([\\d.]+)'))[1];
const run=(tag,quick=false)=>{
 const kv=tag.startsWith('b')?'fp16':'fp32',opts={...cfg.opts,AIOS_LAB_KV:kv,AIOS_LAB_HOT_PROFILE:d+'../0066-q8-hot/routes.tsv'};
 const args=[cfg.args[0],'--set='+d+(quick?'../0068-q8-cold/quick.tsv':'mixed.tsv'),...cfg.args.slice(2)];
 const path=d+tag+'.txt';
 if(!check){
  const fd=fs.openSync(path,'wx');fs.writeSync(fd,JSON.stringify({opts,args})+'\n');
  const t=performance.now(),r=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd],windowsHide:true});
  fs.writeSync(fd,JSON.stringify({status:r.status,wall:(performance.now()-t)/1000})+'\n');fs.closeSync(fd);
 }
 const lines=read(path),pick=k=>lines.filter(l=>l.startsWith(k+'='));
 assert.equal(JSON.parse(lines.at(-1)).status,0);
 const actual=JSON.parse(lines[0]);assert.deepEqual(actual.opts,opts);assert.deepEqual(actual.args,args);
 assert.match(pick('waves')[0],/waves=1 weights=All wfmt=Q8 threads=10 cap=96 residual=false prefix=16 .*direct=true mtp=true/);
 assert.ok(pick('waves')[0].includes('kv='+kv+' wide=true vnni=Q16 depth=auto joint=true'));
 assert.equal(val(pick('hot_k')[0],'hot_k'),42);assert.ok(val(pick('hot_batches')[0],'hot_vectors')>0);
 assert.ok(val(pick('dx12_calls')[0],'heads')>0);
 const req=pick('request'),done=pick('done'),waves=pick('wave'),core=pick('core').filter(l=>l.includes('stage=gen'));
 assert.equal(req.length,quick?4:32);
 for(const array of [done,waves,core])assert.equal(array.length,req.length);
 const data=done.map((l,i)=>{
  const ids=JSON.parse(l.split(' tokens=')[1]),limit=val(req[i],'limit'),stop=l.match(/stop=(\w+)/)[1];
  assert.equal(val(l,'done'),i);assert.equal(val(req[i],'request'),i);
  assert.equal(limit,quick?16:+mixed[i+1].split('\t')[3]);
  assert.equal(ids.length,val(l,'output'));assert.equal(ids.length-1,val(waves[i],'decoded'));
  assert.ok(stop==='limit'?ids.length===limit:stop==='eos'&&[248044,248046].includes(ids.at(-1)));
  return {i,limit,ids,stop,first:val(waves[i],'first'),dt:val(waves[i],'last')-val(waves[i],'first'),kv:val(core[i],'kv')};
 });
 return {tag,req,data,peak:Math.max(...pick('peak_bytes').map(l=>val(l,'peak_bytes')))/2**20};
};
const compare=(a,b)=>{
 assert.deepEqual(a.req,b.req);
 return a.data.flatMap(({i,ids,stop})=>{
  const v=b.data[i];let at=0;while(at<ids.length&&ids[at]===v.ids[at])at++;
  return at===ids.length&&at===v.ids.length&&stop===v.stop?[]:[{i,at,a:ids[at],b:v.ids[at],stop,otherStop:v.stop}];
 });
};
const quick=run('b0',true);
const ref=read(prev+'../../../records/20261221-general-lab/final/35.txt');
const historical=compare({req:ref.filter(l=>l.startsWith('request=')),data:ref.filter(l=>l.startsWith('done=')).map((l,i)=>({i,stop:l.match(/stop=(\w+)/)[1],ids:JSON.parse(l.split(' tokens=')[1])}))},quick);
console.log('historical',historical);
const runs={};
const stats=(r,limit=0)=>{
 const a=r.flatMap(v=>v.data.filter(row=>!limit||row.limit===limit));
 const sum=fn=>a.reduce((s,v)=>s+fn(v),0),n=sum(v=>v.ids.length-1),sec=sum(v=>v.dt);
 return {n,sec,speed:n/sec,kvMs:sum(v=>v.kv)/1e6/n,ttftMs:sum(v=>v.first)*1e3/a.length};
};
for(const tag of ['a1','b1','b2','a2']){
 const m=runs[tag]=run(tag);
 console.log(tag,stats([m]),m.peak,compare(runs.a1,m));
}
const {a1,b1,b2,a2}=runs;
const result={historical,change:compare(a1,b1),repeatA:compare(a1,a2),repeatB:compare(b1,b2),groups:{}};
for(const [tag,group] of Object.entries({a1:[a1],b1:[b1],b2:[b2],a2:[a2],a:[a1,a2],b:[b1,b2]}))
 result.groups[tag]={all:stats(group),short:stats(group,16),long:stats(group,64),peak:group.map(m=>m.peak)};
if(check)assert.deepEqual(JSON.parse(JSON.stringify(result)),JSON.parse(fs.readFileSync(d+'result.json')));
else fs.writeFileSync(d+'result.json',JSON.stringify(result,null,2)+'\n',{flag:'wx'});
assert.deepEqual(result.repeatA,[]);assert.deepEqual(result.repeatB,[]);
