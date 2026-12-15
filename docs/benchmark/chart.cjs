// Run with Node 20+ to regenerate both README charts from the recorded samples.
const {summaries,wide,runs,references}=require('./results.json')
const fs=require('node:fs'),path=require('node:path')
const med=x=>x.toSorted((a,b)=>a-b)[1]
const get=(backend,n=1)=>summaries.find(x=>x.backend===backend&&x.n===n&&x.idx<1)
const svg=(w,h,body)=>`<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><rect width="100%" height="100%" rx="18" fill="#0d1b2b"/><g font-family="Segoe UI,DejaVu Sans,sans-serif" fill="#f1f6fb">${body}</g></svg>`
const text=(x,y,t,size=16,c='#eff5fb',anchor='start',weight=400)=>`<text x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}" font-weight="${weight}" fill="${c}">${t}</text>`
const bar=(x,y,w,h,c)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="4" fill="${c}"/>`
const mint='#5fe3c3',blue='#74b7ff',muted='#a8bdd0',gold='#ffd08a'
const fmt=n=>n.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2,useGrouping:false})
let a=text(38,46,'One prompt, 64 output tokens',26,undefined,'start',600)+text(1006,46,'Qwen3 4B   /   Sky   /   C = 1',16,muted,'end')
a+=text(38,91,'BACKEND',14,muted)+text(290,91,'OUTPUT  /  tok per second',14,muted)+text(1006,91,'FIRST TOKEN  /  ms',14,muted,'end')
const {summary}=require('./cpu8.cjs')
const cases=[['desk','AIOS Desktop · CPU',mint],['term','AIOS Classic · CPU',mint],['cpu','Windows · CPU',blue],['tensor','Windows · GPU Tensor',blue],['packed','Windows · GPU Packed',blue],['cpuRef','llama.cpp · CPU',gold],['cudaRef','llama.cpp · CUDA',gold]]
for(const [i,[key,label,color]] of cases.entries()){
 const guest=summary.find(s=>s.name===key&&s.q==='sky')
 const row=guest?{tps:guest.e2e,ttft:guest.ttft}:key.endsWith('Ref')?references[key.slice(0,-3)]:get(key),y=130+i*49,w=row.tps*2.95
 a+=text(38,y,label,18)+bar(290,y-16,460,18,'#20374c')+bar(290,y-16,w,18,color)+text(771,y,fmt(row.tps),18,color)+text(1006,y,row.ttft?fmt(row.ttft):'—',18,undefined,'end')
}
a+=text(38,486,'AIOS editions · 8 vCPU, 6 trials each     /     Windows · 3 trials     /     llama.cpp · server timings',16,muted)
fs.writeFileSync(path.join(__dirname,'single.svg'),svg(1044,516,a))
let b=text(38,48,'Windows GPU throughput and first-token latency',25,undefined,'start',600)+text(1006,48,'Tensor   /   FP32 KV',16,mint,'end')
b+=text(38,95,'ACTIVE',14,muted)+text(160,95,'TOTAL  /  tok per second',14,muted)+text(745,95,'PER SLOT',14,muted,'end')+text(1006,95,'TTFT P95  /  ms',14,muted,'end')
for(const [i,w] of [16,32,64,96,128].entries()){
 const rows=wide.filter(v=>v.decode===w&&v.trial>0)
 const metric=k=>med(rows.map(v=>v[k])),y=135+i*49
 b+=text(38,y,w,19)+bar(160,y-16,345,18,'#20374c')+bar(160,y-16,metric('tps')*.136,18,mint)+text(522,y,fmt(metric('tps')),18,mint)+text(745,y,fmt(metric('slot')),18,undefined,'end')+bar(795,y-16,metric('ttft95')*.29,18,gold)+text(1006,y,metric('ttft95').toFixed(1),18,gold,'end')
}
b+=text(38,382,'3 runs per width   /   one burst per run   /   all output token IDs matched the independent reference',16,muted)
fs.writeFileSync(path.join(__dirname,'scale.svg'),svg(1044,410,b))
let c=text(38,46,'CPU scaling',26,undefined,'start',600)+text(1006,46,'Median output tok/s   /   three runs',16,muted,'end')
c+=text(38,95,'Windows  ·  12 threads',20,blue)+text(545,95,'AIOS Classic  ·  3 GiB  ·  one request',20,mint)
c+=text(38,123,'Concurrent requests     /     aggregate',15,muted)+text(545,123,'Virtual CPUs     /     sky prompt',15,muted)
for(let i=0;i<4;i++){
 const n=[1,2,4,8][i],v=[4,8,12,16][i],r=get('cpu',n).tps,t=get('vm'+v).tps,y=172+i*48
 c+=text(38,y,n,18)+bar(86,y-16,310,18,'#20374c')+bar(86,y-16,r*3.04,18,blue)+text(484,y,fmt(r),18,blue,'end')
 c+=text(545,y,v,18)+bar(597,y-16,310,18,'#20374c')+bar(597,y-16,t*17,18,mint)+text(998,y,t.toFixed(2),18,mint,'end')
}
c+=text(38,370,'Independent scales. The left panel changes the number of requests. The right changes the CPU count.',16,muted)
fs.writeFileSync(path.join(__dirname,'cpu.svg'),svg(1044,400,c))

// Embed the same three measured trials in the offline comparison.
const data={}
for(const key of ['cpu','cuda']){
 const test=require('./records/llama-'+key+'.json').trials.filter(t=>t.r&&t.idx===0)
 data['llama'+key.toUpperCase()]={label:'llama.cpp · '+key.toUpperCase(),...references[key],
  trials:test.map(({timings:t})=>({tps:64000/(t.prompt_ms+t.predicted_ms),decode:63000/t.predicted_ms}))}
 for(const backend of key==='cpu'?['cpu']:['packed','tensor']){
  const {tps,decode}=get(backend)
  const answers=runs.filter(t=>t.r&&t.backend===backend&&t.n===1&&t.idx===0)
  data[backend]={label:'Windows · '+({cpu:'CPU',packed:'Packed',tensor:'Tensor'})[backend],tps,decode,
   same:answers.filter(x=>test.some(t=>t.r===x.r&&String(x.ids)===String(t.ids))).length,
   trials:answers.map(x=>({tps:64e6/x.us,decode:63e6/(x.ts.at(-1)-x.ts[0])}))}
 }
}
const compare=path.join(__dirname,'compare.html')
fs.writeFileSync(compare,fs.readFileSync(compare,'utf8').replace(/^const data=.*;$/m,()=> 'const data='+JSON.stringify(data)+';'))
