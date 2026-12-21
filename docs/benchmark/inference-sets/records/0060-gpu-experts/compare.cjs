// From repo root. First argument is the evidence directory. Next tags must have identical prompts and budgets.
const fs=require('node:fs'),assert=require('node:assert/strict');
const [dir,...tags]=process.argv.slice(2);
const number=(s,key)=>+s.match(new RegExp('\\b'+key+'=([.\\d]+)'))[1];
const sum=xs=>xs.reduce((x,y)=>x+y,0),round=x=>+x.toFixed(4);
const pct=(xs,p)=>xs.slice().sort((x,y)=>x-y)[Math.min(xs.length-1,Math.floor(xs.length*p))];
function load(tag){
 const path=dir+'/'+tag,ls=fs.readFileSync(path+'.txt','utf8').trim().split(/\r?\n/);
 const pick=k=>ls.filter(l=>l.startsWith(k));
 const end=JSON.parse(ls.at(-1)), opts=JSON.parse(ls[0]).opts;
 assert.equal(end.code,0);assert.equal(end.tag,tag);
 const req=pick('request='),done=pick('done='),waves=pick('wave='),log=pick('waves=')[0],dx=pick('dx12_calls=')[0];
 assert.equal(req.length,done.length);assert.ok(done.length>0);
 assert.equal(waves.length*+opts.AIOS_CPU_WAVE,req.length);
 assert.equal(number(log,'threads'),+opts.AIOS_Q4_THREADS);
 assert.equal(number(log,'waves'),+opts.AIOS_CPU_WAVE);
 assert.match(log,/weights=All wfmt=Q4 .*cap=256 residual=false prefix=\d+ .*mtp=true kv=fp32 .*vnni=Q16 depth=auto joint=true/);
 assert.equal(number(log,'prefix')>0,opts.AIOS_CPU_HEADER==='1');
 assert.equal(!!dx,opts.AIOS_Q4_DX12!=='off');
 assert.equal(opts.AIOS_Q4_GPU_HEAD,'0');
 if(dx){
  assert.match(pick('dx12_device=')[0],/RTX 5070 Laptop/);
  assert.ok(pick('dx12_mode=')[0].startsWith('dx12_mode='+opts.AIOS_Q4_DX12+' '));
  assert.ok(number(dx,'heads')>0);
  assert.equal(number(dx,'checked')>0,opts.AIOS_DX_VERIFY==='1');
  assert.equal(number(dx,'streamed')>0,opts.AIOS_Q4_DX12==='gpu');
 }
 const answers=done.map((l,i)=>{
  const ids=JSON.parse(l.split(' tokens=')[1]);
  assert.equal(number(req[i],'request'),number(l,'done'));assert.equal(ids.length,number(l,'output'));
  return [number(l,'done'),l.match(/stop=(\w+)/)[1],ids];
 });
 const tok=sum(answers.map(a=>a[2].length)), gen=sum(waves.map(l=>number(l,'decoded')));
 assert.equal(tok-gen,done.length);
 const sec=sum(waves.map(l=>number(l,'last'))),dt=sec-sum(waves.map(l=>number(l,'first')));
 const ttft=done.map(l=>number(l,'ttft')), gaps=waves.flatMap(l=>Array.from(l.matchAll(/\(([\d.]+), \d+, \d+, \d+\)/g),m=>+m[1]).slice(1));
 const mem=pick('peak_bytes='),cpu=number(mem.at(-1),'cpu_ms')/1e3;
 const metrics={tag,tok,gen,sec:round(sec),dt:round(dt),decode:round(gen/dt),full:round(tok/sec),
    ttft:round(pct(ttft,.5)),ttft95:round(pct(ttft,.95)),gap95:round(pct(gaps,.95)),
    wall:round(end.wall),peak:round(Math.max(...mem.map(l=>number(l,'peak_bytes')))/2**30),cpuSec:cpu,dx};
 if(fs.existsSync(path+'.csv')){
    const raw=fs.readFileSync(path+'.csv','utf8').trim().split(/\r?\n/).slice(1);
    const samples=raw.map(l=>l.split(',').slice(1).map(Number)).filter(a=>a.length===5&&a.every(Number.isFinite)&&a[1]>=0&&a[1]<=100);
    metrics.invalidSamples=raw.length-samples.length;
    if(samples.length) Object.assign(metrics,{samples:samples.length,vram:Math.max(...samples.map(a=>a[0])),gpuAvg:round(sum(samples.map(a=>a[1]))/samples.length),gpuMax:Math.max(...samples.map(a=>a[1])),maxW:Math.max(...samples.map(a=>a[2])),maxC:Math.max(...samples.map(a=>a[3]))});
 }
 return {req,answers,metrics};
}
const runs=tags.map(load),base=runs[0];
for(const r of runs){
 assert.deepEqual(r.req,base.req);
 r.metrics.mismatch=r.answers.flatMap((x,i)=>JSON.stringify(x)===JSON.stringify(base.answers[i])?[]:[i]);
}
console.log(JSON.stringify(runs.map(r=>r.metrics),null,2));
if(runs.some(r=>r.metrics.mismatch.length))process.exitCode=1;
