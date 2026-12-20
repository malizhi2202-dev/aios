// Compare per-request IDs, inputs, stops, wall time and first-token latency.
const fs=require('node:fs'),assert=require('node:assert/strict');
const dir=__dirname+'/';
const sum=a=>a.reduce((x,y)=>x+y,0), round=x=>+x.toFixed(4);
const num=(l,k)=>Number(l.match(new RegExp('\\b'+k+'=([.\\d]+)'))[1]);
const percentile=(v,p)=>v.slice().sort((a,b)=>a-b)[Math.min(v.length-1,Math.floor(v.length*p))];
function load(tag){
 const lines=fs.readFileSync(dir+tag+'.txt','utf8').trim().split(/\r?\n/);
 const finish=JSON.parse(lines.at(-1));
 assert.equal(finish.code,0);
 const waves=lines.filter(l=>l.startsWith('wave='));
 const done=lines.filter(l=>l.startsWith('done='));
 const inputs=lines.filter(l=>l.startsWith('request='));
 assert.equal(done.length,tag.startsWith('check')||tag.includes('repeat')?2:tag.endsWith('long')?1:32);
 assert.equal(inputs.length,done.length);
 const output=done.map(l=>[l.match(/^done=(\d+)/)[1],l.match(/stop=(\w+)/)[1],JSON.parse(l.split(' tokens=')[1])]);
 if(tag.includes('repeat')){
   assert.equal(inputs[0],inputs[1]);
   assert.deepEqual(output[0],output[1]);
 }
 const gpu=lines.find(l=>l.startsWith('cuda_head_calls='));
 const init=lines.find(l=>l.startsWith('cuda_head_bytes='));
 const opts=JSON.parse(lines[0]).opts;
 assert.equal(!!gpu,opts.AIOS_Q4_GPU_HEAD!=='0');
 if(gpu){
   assert.equal(num(init,'cuda_head_bytes'),286064640);
   assert.ok(num(gpu,'cuda_head_calls')>0);
   assert.equal(gpu.includes('verify=true'),opts.AIOS_Q4_GPU_HEAD==='verify');
 }
 const log=lines.find(l=>l.startsWith('waves='));
 assert.equal(num(log,'threads'),+opts.AIOS_Q4_THREADS);
 assert.equal(num(log,'waves'),+opts.AIOS_CPU_WAVE);
 assert.match(log,/weights=All wfmt=Q4 .*cap=256 residual=false prefix=0 .*mtp=true kv=fp32 .*vnni=Q16 depth=auto joint=true/);
 assert.ok(lines.some(l=>l.startsWith('preload_ready ')&&l.includes('requested=off')));
 assert.equal(waves.length*num(log,'waves'),done.length);
 const gaps=waves.flatMap(l=>Array.from(l.matchAll(/\(([\d.]+), \d+, \d+, \d+\)/g),m=>Number(m[1])).slice(1));
 assert.ok(gaps.length);
 const lengths=done.map(l=>num(l,'input'));
 const end=done.map(l=>num(l,'total'));
 const cpuSec=num(lines.filter(l=>l.startsWith('peak_bytes=')).at(-1),'cpu_ms')/1000;
 return {tag,inputs,output,gpu,init,wall:finish.wall,ttft:done.map(l=>num(l,'ttft')),gaps,lengths,end,cpuSec,
  peak:Math.max(...lines.filter(l=>l.startsWith('peak_bytes=')).map(l=>num(l,'peak_bytes')))/2**30,
  all:sum(done.map(l=>num(l,'output'))),sec:sum(waves.map(l=>num(l,'last'))),
  gen:sum(waves.map(l=>num(l,'decoded'))),dt:sum(waves.map(l=>num(l,'last')-num(l,'first'))),
  moe:sum(waves.map(l=>num(l,'moe_ms')))/1000};
}
function metric(rr){
 const v=k=>sum(rr.map(r=>r[k]));
 const lens=rr.flatMap(r=>r.lengths);
 return {tokens:v('all'),input:[Math.min(...lens),Math.max(...lens)],full:round(v('all')/v('sec')),decode:round(v('gen')/v('dt')),
 end95:round(percentile(rr.flatMap(r=>r.end),.95)),cpuSec:round(v('cpuSec')),
 ttft:round(percentile(rr.flatMap(r=>r.ttft),.5)),gap95:round(percentile(rr.flatMap(r=>r.gaps),.95)),
 peak:round(Math.max(...rr.map(r=>r.peak))),moe:round(v('moe')/v('sec')),wall:round(v('wall'))};
}
const runs=process.argv.slice(2).map(load);
const base=runs[0],rows=runs.map(r=>{
 assert.deepEqual(r.inputs,base.inputs.slice(0,r.inputs.length));
 const mismatch=r.output.flatMap((x,i)=>JSON.stringify(x)===JSON.stringify(base.output[i])?[]:[i]);
 return {tag:r.tag,...metric([r]),mismatch,gpu:r.gpu,init:r.init};
});
const groups={};
for(const [name,tags] of Object.entries({cpu8:['a8','d8'],cpu12:['b12','c12'],cpuHot:['d8','e8'],hybrid:['g1','g2'],
 cpu12Hot:['f12','h12'],gpu12:['g12','g12b'],cpuLong:['cpu12long','cpu12blong'],gpuLong:['g12long','g12blong'],
 cpuRepeat:['cpu8repeatlong','cpu8brepeatlong'],gpuRepeat:['g8repeatlong','g8brepeatlong']})){
 const rr=runs.filter(r=>tags.includes(r.tag));
 if(rr.length===2) groups[name]=metric(rr);
}
console.log(JSON.stringify({rows,groups},null,2));
if(rows.some(r=>r.mismatch.length))process.exitCode=1;
