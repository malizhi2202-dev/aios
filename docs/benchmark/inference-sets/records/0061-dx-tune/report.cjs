// node report.cjs [short|long|repro]. Checks all scheduled comparisons and the old 0053 log.
const fs=require('node:fs'),assert=require('node:assert/strict'),{execFileSync}=require('node:child_process');
const dir=__dirname+'/';
const logs=fs.readdirSync(dir);
const sum=a=>a.reduce((x,y)=>x+y,0),round=x=>+x.toFixed(4);
const read=f=>fs.readFileSync(dir+f+'.txt','utf8').trim().split(/\r?\n/);
function compare(tags){
 const s=execFileSync(process.execPath,[dir+'../0060-gpu-experts/compare.cjs',dir,...tags],{encoding:'utf8'});
 const result=JSON.parse(s);
 assert.ok(result.every(x=>x.mismatch.length===0));
 return result;
}
function pool(rr){
 const v=k=>sum(rr.map(r=>r[k]));
 return {decode:round(v('gen')/v('dt')),full:round(v('tok')/v('sec')),wall:round(v('wall')/rr.length),
  peak:Math.max(...rr.map(r=>r.peak)),vram:Math.max(...rr.map(r=>r.vram)),runs:rr.map(r=>r.tag)};
}
function pairs(rows,lane,work){
 const filter=mode=>rows.filter(r=>r.tag.startsWith(mode+'-16-'+lane+'-'+(mode==='cpu'?0:10)+'-'+work+'-')&&!r.tag.endsWith('-n'));
 const [a,b]=[filter('cpu'),filter('head')];
 assert.equal(a.length,2);assert.equal(b.length,2);
 const cpu=pool(a),hybrid=pool(b);
 return {cpu,hybrid,deltaDecode:round((hybrid.decode/cpu.decode-1)*100),deltaFull:round((hybrid.full/cpu.full-1)*100)};
}
function historical(tag){
 const lines=read(tag),all=k=>lines.filter(l=>l.startsWith(k));
 const waves=all('wave='),done=all('done='),req=all('request=');
 const n=(l,k)=>Number(l.match(new RegExp('\\b'+k+'=([\\d.]+)'))[1]);
 assert.equal(waves.length,12);assert.equal(done.length,96);assert.equal(req.length,96);
 const passes=[0,1,2].map(i=>{
  const w=waves.slice(4*i,4*i+4),d=done.slice(32*i,32*i+32);
  const sec=sum(w.map(l=>n(l,'last'))),dt=sec-sum(w.map(l=>n(l,'first')));
  const gen=sum(w.map(l=>n(l,'decoded'))),tok=sum(d.map(l=>n(l,'output')));
  assert.equal(gen,tok-32);
  return {sec,dt,gen,tok,decode:round(gen/dt),full:round(tok/sec)};
 });
 const measured=passes.slice(1);
 return {tag,passes,decode:round(sum(measured.map(r=>r.gen))/sum(measured.map(r=>r.dt))),
 full:round(sum(measured.map(r=>r.tok))/sum(measured.map(r=>r.sec))),
 answers:done.map((l,i)=>[req[i],n(l,'done'),l.match(/stop=(\w+)/)[1],JSON.parse(l.split(' tokens=')[1])])};
}
for(const work of process.argv.slice(2)){
 const tags=logs.filter(f=>/^(cpu|head)-/.test(f)&&f.endsWith('.txt')&&f.includes('-'+work)).map(f=>f.slice(0,-4));
 const rows=compare(tags);
 const report={rows};
 if(work==='short'){
   assert.equal(rows.length,14);
   report.single=pairs(rows,1,work);report.eight=pairs(rows,8,work);
   const t=read('cpu-16-8-0-tune').filter(l=>l.startsWith('done='));
   const s=read(tags[0]).filter(l=>l.startsWith('done='));
   for(let i=0;i<8;i++)assert.equal(t[i].split(' tokens=')[1],s[i].split(' tokens=')[1]);
 }
 if(work==='long') report.single=pairs(rows,1,work);
 if(work==='repro'){
   assert.equal(rows.length,2);
   const baseline=historical('../0053-resident/w8');
   const all=[baseline,...tags.map(historical)];
   for(const item of all)assert.deepEqual(item.answers,baseline.answers);
   report.history=all.map(({answers,...metrics})=>metrics);
 }
 fs.writeFileSync(dir+work+'-report.json',JSON.stringify(report,null,2)+'\n');
 const {rows:_,...summary}=report;console.log(work,JSON.stringify(summary,null,2));
}
