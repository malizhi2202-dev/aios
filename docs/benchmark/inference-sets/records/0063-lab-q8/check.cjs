// Compare runs only within a precision. Preserve all discrepancies.
const fs=require('node:fs'),assert=require('node:assert/strict');
const dir=__dirname+'/',tags=process.argv.slice(2);
const n=(s,k)=>+s.match(new RegExp('\\b'+k+'=([.\\d]+)'))[1];
const sum=a=>a.reduce((x,y)=>x+y,0), round=x=>+x.toFixed(4);
function pct(a,p){return a.slice().sort((x,y)=>x-y)[Math.floor(p*a.length)]}
function load(tag){
 const lines=fs.readFileSync(dir+tag+'.txt','utf8').trim().split(/\r?\n/),pick=s=>lines.filter(l=>l.startsWith(s));
 const cfg=JSON.parse(lines[0]).opts,end=JSON.parse(lines.at(-1)),head=pick('waves=')[0];
 const name=require('node:path').basename(tag);
 const [fmt,flags,load]=name.split('-');
 assert.equal(end.code,0);assert.equal(end.tag,name);
 assert.match(head,/weights=All .*mtp=true kv=fp32 .*vnni=Q16 depth=auto joint=true/);
 assert.ok(head.includes('wfmt='+(fmt==='q4'?'Q4':'Q8')));
 assert.equal(head.includes('residual=true'),fmt==='mix');
 assert.equal(n(head,'cap'),fmt==='q4'?256:flags.includes('s')?96:88);
 assert.equal(n(head,'threads'),+cfg.AIOS_Q4_THREADS);
 assert.equal(n(head,'waves'),({two:2,four:4,eight:8}[load]??1));
 assert.equal(n(head,'prefix'),load==='long'?0:16);
 assert.ok(!lines.some(l=>/CUDA free|cuda_head/.test(l)));
 const dx=/^[he]/.test(flags),expert=flags.startsWith('e');
 assert.equal(pick('dx12_device=').length,dx?1:0);
 if(dx){
   assert.match(pick('dx12_mode=')[0],/dx12_mode=head matrices=1 /);
   const rec=pick('dx12_calls=')[0];
   assert.ok(n(rec,'heads')>0);
   assert.equal(n(rec,'experts')>0,expert);
   assert.equal(n(pick('dx12_expert_layers=')[0],'dx12_expert_layers'),expert?10:0);
   if(flags==='ev')assert.ok(n(rec,'checked')>248320*n(rec,'heads'));
   else assert.equal(n(rec,'checked'),flags==='hv'?248320*n(rec,'heads'):0);
 }
 assert.equal(pick('cpu_mapped_layers=40').length,flags.includes('m')?1:0);
 if(flags.includes('m'))assert.equal(n(pick('cpu_mapped_layers=40')[0],'residual_layers'),fmt==='mix'?30:0);
 if (cfg.AIOS_LAB_Q8_LOOKAHEAD!==undefined) {
   assert.equal(cfg.AIOS_LAB_Q8_LOOKAHEAD,String(flags.split('p').length-1));
   assert.equal(cfg.AIOS_CPU_VECTOR_TOP,flags.includes('v')&&!dx?'1':'0');
   assert.equal(cfg.AIOS_CPU_RESIDUAL_DIR,fmt==='mix'?'output/cpu-0037/residual':'off');
   assert.equal(cfg.AIOS_Q4_DX12,fmt==='q4'&&dx?'head':'off');
   assert.equal(cfg.AIOS_LAB_Q8_DX12??'off',fmt!=='q4'&&dx?'head':'off');
 }
 const req=pick('request='),done=pick('done='),waves=pick('wave=');
 assert.equal(done.length,req.length);assert.equal(done.length,n(head,'waves')*waves.length);
 const output=done.map((l,i)=>{
   const ids=JSON.parse(l.split(' tokens=')[1]);
   assert.equal(ids.length,n(l,'output'));assert.equal(n(req[i],'request'),n(l,'done'));
   return [n(l,'done'),l.match(/stop=(\w+)/)[1],ids]
 });
 const gen=sum(waves.map(l=>n(l,'decoded'))),all=sum(done.map(l=>n(l,'output')));
 const sec=sum(waves.map(l=>n(l,'last'))),dt=sec-sum(waves.map(l=>n(l,'first')));
 assert.equal(gen,all-done.length);
 const inputs=done.map(l=>n(l,'input')),ttft=done.map(l=>n(l,'ttft')),res=pick('peak_bytes=');
 const gaps=waves.flatMap(l=>Array.from(l.matchAll(/\(([\d.]+), \d+, \d+, \d+\)/g),m=>+m[1]).slice(1));
 const field=k=>sum(waves.map(l=>n(l,k)));
 const early=k=>waves.reduce((a,l)=>a+(l.includes(' '+k+'=')?n(l,k):0),0);
 const metrics={tag,issued:early('prefetch'),useful:early('useful'),requests:done.length,inputs:[Math.min(...inputs),Math.max(...inputs)],all,gen,dt:round(dt),sec:round(sec),
    decode:round(gen/dt),full:round(all/sec),first:round(ttft[0]),median:round(pct(ttft,.5)),p95:round(pct(gaps,.95)),wall:round(end.wall),
    peak:round(Math.max(...res.map(l=>n(l,'peak_bytes')))/2**30),faults:n(res.at(-1),'faults'),cpu:n(res.at(-1),'cpu_ms')/1000,
    misses:field('misses'),wait:round(field('wait_ms')/1000),attempted:field('attempted'),accepted:field('accepted')};
 return {req,output,metrics};
}
const group=tags.map(load),base=group[0];
for(const r of group){
 assert.deepEqual(r.req,base.req);
 r.metrics.diff=r.output.flatMap((v,i)=>JSON.stringify(v)===JSON.stringify(base.output[i])?[]:[i]);
}
console.log(JSON.stringify(group.map(r=>r.metrics),null,2));
if(group.some(r=>r.metrics.diff.length))process.exitCode=1;
