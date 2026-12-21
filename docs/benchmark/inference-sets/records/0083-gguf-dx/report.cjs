// Aggregate time, never average request rates. Single-stream decode excludes TTFT.
// Batched runs have no per-lane timestamps and therefore include prefill.
const fs=require('node:fs'),assert=require('node:assert/strict');
const dir=__dirname+'/',size=process.argv[2],peek=process.argv.includes('--peek');
assert.ok(['4','06'].includes(size));
const read=f=>fs.readFileSync(dir+f,'utf8').replace(/^\uFEFF/,'').trimEnd();
const lines=f=>read(f).split(/\r?\n/),sum=a=>a.reduce((x,y)=>x+y,0);
const rnd=x=>+x.toFixed(5);
const pct=(a,b)=>rnd((b/a-1)*100);
const q=(a,p)=>a.slice().sort((x,y)=>x-y)[Math.ceil(a.length*p)-1];
const ref=JSON.parse(lines('../../../records/20261221-general-lab/final/'+size+'.txt')[0]).ids;
const long=lines('../../0083-ggufdx83.tsv').slice(1).filter(l=>l.split('\t')[4]==='long').map(l=>+l.split('\t')[1]);
const diffs=[],trials={},means={};
const markers=['a1','b1','b2','a2'];
function inspect(t,kind){
 const p=size+'-'+t+'-'+kind,m=JSON.parse(read(p+'.json')),cap=kind==='short'?16:64;
 const gpu=t.startsWith('b'),log=read(p+'.err.txt'),rows=lines(p+'.txt').map(l=>JSON.parse(l));
 const input=lines(kind+'.ids').map(l=>l.split('|').map(x=>x.trim().split(' ').length));
 const times=log.split(/\r?\n/).filter(l=>/^(first_ns|batch)=/.test(l));
 assert.equal(m.tag,p);assert.equal(m.exit,0);assert.equal(m.mode,gpu?'head':'off');assert.equal(m.timing,'1');
 assert.equal(m.layout,'matrix');assert.equal(m.args[0],'generate');assert.equal(+m.args[2],cap);assert.equal(+m.args[3],8);
 assert.equal(m.args[1],size==='4'?'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf':'models/Qwen3-0.6B-Q4_K_M.gguf');
 assert.ok(m.modules.includes('aios-lab.exe'));assert.equal(m.modules.includes('aios_dx12.dll'),gpu);
 assert.ok(!m.modules.some(s=>/^(nvcuda|cuda|cublas|cudnn|torch|onnxruntime|nvinfer|llama)/i.test(s)));
 assert.equal(rows.length,cap===16?61:9);assert.equal(times.length,rows.length);assert.equal(rows.length,input.length);
 assert.match(log,gpu?/ready backend=cpu\+dx12 format=Gguf arch=qwen3/:/ready backend=cpu format=Gguf arch=qwen3/);
 const idMap=cap===16?Array.from({length:32},(_,i)=>i):long;
 const data=[],gold=trials.a1?.[kind]?.data;
 let calls=0,vectors=0,cursor=0,last=1;
 for(const [i,row] of rows.entries()){
   const width=input[i].length,ids=width===1?[row.ids]:row.ids;
   assert.equal(row.stop,'limit');assert.equal(ids.length,width);
   if(i===0)assert.deepEqual(row.ids.slice(0,16),ref);
   if(last!==width){cursor=0;last=width}
   const idx=i===0?[-1]:idMap.slice(cursor,cursor+width);
   if(i>0)cursor+=width;
   assert.equal(idx.length,width);
   const req={width,idx,ids};
   if(width===1){
      assert.equal(row.input,input[i][0]);
      const [,first,gaps]=times[i].match(/^first_ns=(\d+) gaps_ns=(\[.*\])$/);
      req.first=+first;req.gaps=JSON.parse(gaps);
      assert.equal(req.gaps.length,cap-1);
      req.dt=sum(req.gaps);req.ns=req.first+req.dt;
      calls+=cap;vectors+=cap;
   }else{
      assert.equal(row.batch,width);
      const [,w,ns]=times[i].match(/^batch=(\d+) total_ns=(\d+)$/);
      assert.equal(+w,width);req.ns=+ns;
      const unique=[...new Set(input[i])];
      calls+=cap-1+unique.length;
      vectors+=(cap-1)*width+sum(unique.map(k=>input[i].filter(len=>len>=k).length));
   }
   assert.ok(req.ns>0);
   for(const [lane,out] of ids.entries()){
     assert.equal(out.length,cap);
     assert.ok(out.every(x=>Number.isInteger(x)&&x>=0&&x<151936&&x!==151644));
     const check=(base,against)=>{
       const at=out.findIndex((x,j)=>x!==base[j]);
       if(at!==-1)diffs.push({t,kind,i,lane,id:idx[lane],against,at,expected:base[at],got:out[at]});
     };
     if(gold)check(gold[i].ids[lane],'cpu-a1');
     if(width>1)check(data[1+idx[lane]].ids[0],'single');
   }
   data.push(req);
 }
 let projected=0;
 if(gpu){
  const [,devCalls,devVec,checked,ms]=log.match(/dx6_calls=(\d+) vectors=(\d+) checked_logits=(\d+) projection_ms=([\d.]+)/);
  assert.equal(+devCalls,calls);assert.equal(+devVec,vectors);assert.equal(+checked,0);projected=+ms;
  assert.ok(projected>0);assert.match(log,/dx12_device=.*5070 Laptop/);
  assert.match(log,size==='4'?/hidden=2560 bytes=419343360 verify=false/:/hidden=1024 bytes=167737344 verify=false/);
 }else assert.doesNotMatch(log,/dx6_|dx12_device/);
 const samples=lines(p+'.csv').map(l=>l.split(',').map(x=>x.trim()));
 const valid=samples.map(x=>Number(x[1])).filter(x=>x>=0&&x<=100);
 const mb=samples.map(x=>Number(x[2])).filter(x=>x>=0&&x<=8192);
 const stamps=samples.map(x=>Date.parse(x[0])).filter(Number.isFinite);
 const maxGap=stamps.length>1?Math.max(...stamps.slice(1).map((x,i)=>x-stamps[i])):null;
 const stats={loadMs:+log.match(/load_ns=(\d+)/)[1]/1e6,wall:m.wall,peakMiB:rnd(m.peak/1048576),
  cpuPct32:rnd(100*m.cpuSample/m.wall/32),valid:valid.length,samples:samples.length,maxGap,
  gpuPct:valid.length?rnd(sum(valid)/valid.length):null,cardMiB:mb.length?Math.max(...mb):null,
  calls:gpu?calls:0,vectors:gpu?vectors:0,projected};
 return {data,stats};
}
function metrics(array){
 const calc=(kind,width)=>{
  const a=array.flatMap(t=>trials[t][kind].data.slice(1).filter(r=>r.width===width));
  const seconds=sum(a.map(r=>r.ns))/1e9;
  const tokens=sum(a.map(r=>sum(r.ids.map(x=>x.length))));
  const full=rnd(tokens/seconds);
  if(width>1)return {tokens,seconds,full,perLane:rnd(full/width)};
  const first=a.map(x=>x.first/1e6),gaps=a.flatMap(r=>r.gaps.map(x=>x/1e6));
  return {tokens,seconds,full,decode:rnd(1e3*gaps.length/sum(gaps)),firstMs:rnd(sum(first)/first.length),
    firstP95:q(first,.95),stepP50:q(gaps,.5),stepP95:q(gaps,.95),stepMax:Math.max(...gaps)};
 };
 const stats={s:calc('short',1),l:calc('long',1)};
 for(const w of [2,4,8])stats['w'+w]=calc('short',w);
 return stats;
}
for(const t of markers){
 if(peek&&!fs.existsSync(dir+size+'-'+t+'-long.json'))break;
 trials[t]={short:inspect(t,'short'),long:inspect(t,'long')};
 means[t]=metrics([t]);
}
if(peek){console.log(means,diffs.slice(0,3));process.exit(0)}
means.a=metrics(['a1','a2']);means.b=metrics(['b1','b2']);
const changes={};
for(const k of ['1','2','']){
 const a=means['a'+k],b=means['b'+k];
 changes[k||'combined']=Object.fromEntries(Object.keys(a).map(w=>[w,Object.fromEntries(Object.keys(a[w]).map(m=>[m,pct(a[w][m],b[w][m])]))]));
}
const byId={};
for(const kind of ['short','long']){
 const single=t=>trials[t][kind].data.slice(1).filter(r=>r.width===1);
 byId[kind]=single('a1').map(({idx},i)=>{
    const get=(tag,k)=>sum([1,2].map(n=>single(tag+n)[i][k]));
    return {id:idx[0],decodePct:pct(get('b','dt'),get('a','dt')),firstPct:pct(get('a','first'),get('b','first'))};
 });
}
const resources=Object.fromEntries(markers.map(t=>[t,[trials[t].short.stats,trials[t].long.stats]]));
console.log(JSON.stringify({size,means,changes,byId,diffs,resources},null,2));
if(diffs.length)process.exitCode=1;
