const fs=require('node:fs'),assert=require('node:assert/strict');
const read=file=>fs.readFileSync(__dirname+'/'+file,'utf8').trim().split(/\r?\n/);
const sum=a=>a.reduce((p,n)=>p+n,0),round=x=>+x.toFixed(3);
const pct=(a,p)=>a.slice().sort((a,b)=>a-b)[Math.ceil(a.length*p)-1];
const val=(s,k)=>Number(s.match(new RegExp('\\b'+k+'=([.0-9]+)'))[1]);
const set=read('../../0089-chain.tsv').slice(1).map(x=>x.split('\t'));
let ref=null;
function load(tag){
 const lines=read(tag+'.txt'),get=k=>lines.filter(l=>l.startsWith(k+'='));
 const b=tag.startsWith('b'),cfg=JSON.parse(lines[0]),end=JSON.parse(lines.at(-1));
 assert.equal(end.status,0);assert.equal(end.tag,tag);
 assert.equal(cfg.opts.AIOS_LAB_GSQ_CHAIN,b?'1':'0');
 assert.equal(cfg.opts.AIOS_LAB_GSQ_VERIFY,'0');
 assert.match(get('waves')[0],/waves=1 .*wfmt=Q8 threads=10 cap=96 residual=false prefix=16 .*mtp=true kv=fp32 .*joint=true/);
 assert.equal(val(get('hot_k')[0],'hot_k'),36);
 assert.equal(get('gsq_upload').length,3);
 const info=get('gsq_chain')[0];
 assert(info.startsWith('gsq_chain='+b+' '));
 const batches=val(info,'batches'),submissions=val(info,'submissions'),ms=val(info,'gsq_ms');
 assert.equal(submissions,batches*(b?1:3));
 {
  const [line]=get('gsq_gpu_vectors');
  const v=JSON.parse(line.split('=')[1].split(' gsq_checked')[0]);
  assert.deepEqual(v.flatMap((n,i)=>n?[i]:[]),[7,13,37]);
  assert.equal(val(line,'gsq_checked'),0);
  assert.equal(v[7],v[13]);assert.equal(v[7],v[37]);
 }
 const invariant={...cfg,opts:{...cfg.opts},hashes:{...cfg.hashes},requests:get('request')};
 delete invariant.opts.AIOS_LAB_GSQ_CHAIN;
 if(ref)assert.deepEqual(invariant,ref);else ref=invariant;
 const done=get('done'),waves=get('wave'),text=lines.filter(l=>l.startsWith('{"text":')).map(l=>JSON.parse(l).text);
 for(const arr of [done,waves,get('request'),set,text])assert.equal(arr.length,32);
 const data=waves.map((w,i)=>{
  const l=done[i],ids=JSON.parse(l.split(' tokens=')[1]),stop=l.match(/stop=(\w+)/)[1];
  assert.equal(val(w,'wave'),i);assert.equal(val(l,'done'),i);
  assert.equal(val(w,'decoded'),ids.length-1);
  assert(stop==='limit'?ids.length===+set[i][3]:stop==='eos'&&[248044,248046].includes(ids.at(-1)));
  const gaps=Array.from(w.matchAll(/\(([\d.]+), \d+, \d+, \d+\)/g),m=>+m[1]).slice(1);
  return {i,ids,stop,text:text[i],gen:ids.length-1,dt:val(w,'last')-val(w,'first'),ttft:val(l,'ttft'),gaps};
 });
 const csv=read(tag+'.csv').map(l=>l.split(',').map(Number)).filter(a=>a.length===5&&a[2]>0);
 const resource={batches,submissions,ms,usPerBatch:round(ms*1000/batches),peakMiB:Math.max(...csv.map(a=>a[2])),peakGpuPct:Math.max(...csv.map(a=>a[1])),peakRssMiB:round(Math.max(...get('peak_bytes').map(l=>val(l,'rss_bytes')))/1048576),wall:round(end.wall)};
 return {tag,data,resource};
}
function stats(data){
 const gen=sum(data.map(x=>x.gen)),dt=sum(data.map(x=>x.dt)),ttft=data.map(x=>x.ttft);
 return {gen,dt:round(dt),decode:round(gen/dt),endToEnd:round((gen+data.length)/(dt+sum(ttft))),first:round(ttft[0]),median:round(pct(ttft,0.5)),gapP95ms:round(pct(data.flatMap(x=>x.gaps),0.95))};
}
const rows=['a1','b1','b2','a2'].map(load);
function summary(data){return {all:stats(data),short:stats(data.filter(x=>+set[x.i][3]===16)),long:stats(data.filter(x=>+set[x.i][3]===64))}}
const res={};
for(const {tag,data,resource} of rows)res[tag]={...summary(data),resource};
for(const k of ['a','b']){
 const [one,two]=rows.filter(r=>r.tag[0]===k);
 assert.deepEqual(one.data.map(x=>[x.ids,x.stop]),two.data.map(x=>[x.ids,x.stop]));
 res[k]=summary(one.data.concat(two.data));
}
const changes=[];
for(const [i,x] of rows[0].data.entries()){
 const y=rows[1].data[i];if(JSON.stringify(x.ids)!==JSON.stringify(y.ids)||x.stop!==y.stop)
 changes.push({i,prompt:set[i][6],a:x.text,b:y.text,stop:[x.stop,y.stop]});
}
res.changed=changes.map(x=>x.i);
// Post-hoc diagnostic. Never substitute this subset for the predeclared ABBA result.
for(const k of ['a','b']){
 const same=rows.filter(r=>r.tag[0]===k).flatMap(r=>r.data.filter(x=>!res.changed.includes(x.i)));
 if(same.length)res[k].matched=stats(same);
}
fs.writeFileSync(__dirname+'/changes.json',JSON.stringify(changes,null,2)+'\n');
fs.writeFileSync(__dirname+'/stats.json',JSON.stringify(res,null,2)+'\n');
console.log(res);
