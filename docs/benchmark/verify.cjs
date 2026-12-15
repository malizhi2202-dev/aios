// Run from the repository root with Node 20+. This only reads measurement files.
const fs=require('node:fs'), assert=require('node:assert/strict')
const {runs,wide,summaries,meta,references}=require('./results.json')
const median=values=>{
  const xs=values.toSorted((a,b)=>a-b)
  return +((xs[(xs.length-1)>>1]+xs[xs.length>>1])/2).toFixed(3)
}
const schedule=meta.order.map(s=>s.split(','))
for(let i=1;i<schedule.length;i++)assert(Date.parse(schedule[i][1])>=Date.parse(schedule[i-1][2]))
for(const s of summaries){
  const rows=runs.filter(x=>x.r>0&&x.n===s.n&&x.backend===s.backend&&(s.idx<0||s.idx===x.idx))
  assert.equal(rows.length,3*s.n)
  const batches=[1,2,3].map(r=>rows.filter(x=>x.r===r))
  for(const b of batches){
    assert.equal(new Set(b.map(x=>x.us)).size,1)
    assert.equal(new Set(b.map(x=>x.idx)).size,s.n)
    for(const row of b){
      assert(row.ts.at(-1)<=row.us&&row.ts[0]>0)
      assert(row.ts.every((t,i)=>i===0||t>=row.ts[i-1]))
      if(!row.cpus)assert.equal(row.ts.length,row.ids.length)
      if(row.backend==='cpu')assert(row.cpu>0&&row.gpu===0)
      if(['tensor','packed'].includes(row.backend))assert(row.gpu>0&&row.cpu===0)
    }
  }
  assert.equal(s.tps,median(batches.map(b=>1e6*b.reduce((sum,x)=>sum+x.ids.length,0)/b[0].us)))
  assert.equal(s.ttft,median(rows.map(x=>x.ts[0]/1000)))
  assert.equal(s.decode,median(rows.map(x=>(x.ids.length-1)*1e6/(x.ts.at(-1)-x.ts[0]))))
  assert.equal(s.ms,median(rows.map(x=>x.us/1000)))
  for(const [backend,key] of [['cpu','sameCPU']]){
    const same=rows.filter(x=>runs.some(y=>y.r===x.r&&y.n===x.n&&y.backend===backend&&y.q===x.q&&String(y.ids)===String(x.ids)))
    assert.equal(s[key],same.length)
  }
}
const records=file=>fs.readFileSync(__dirname+'/records/'+file,'utf8').replaceAll('\r','')
const ref=records('greedy.ids').trim().split('\n')
assert.equal(ref.length,128)
for(const x of wide){
  assert.equal(x.decode,x.exact)
  assert.equal(x.tokens,ref.slice(0,x.decode).reduce((a,s)=>a+s.trim().split(' ').length,0))
  assert.equal(x.tokens,x.gold)
  assert(Math.abs(x.tps-x.tokens/x.sec)<0.01)
}

const build=JSON.parse(records('cpu-build.json'))
assert.equal(build.sha256,meta.hashes[1])
assert.equal(build.profile,'release')
assert.deepEqual(build.rustflags,['-C','target-cpu=native'])
const stats=records('cpu.txt')
assert.match(stats,/cpu_threads=12 small_batch_cap=8 caller_pinned=true/)
assert.match(stats,/repacked_isa=avx512vnni cpu_forecast=3/)
assert.match(stats,/repacked_bytes: 2545867520.*gpu_rows: 0/)
assert.match(records('tensor.txt'),/cuda_graphs=10 graph_launches=719/)
const server=records('llama-runtime.txt')
assert.match(server,/offloaded 37\/37 layers to GPU/)
assert.equal(server.match(/n_slots = 1, n_ctx_slot = 256/g).length,2)
assert.equal(server.match(/n_threads = 12/g).length,2)
const sky=(backend)=>runs.filter(x=>x.backend===backend&&x.n===1&&x.idx===0&&x.r)
for(const t of sky('cpu')){
 assert.deepEqual([t.input,t.ids.length,t.forwards,t.accepted],[16,64,48,16])
}
assert.deepEqual(schedule.map(x=>x[0]),['cpu','tensor','packed','wide','llama-cpu','llama-cuda'])
const serverRuns={}
for(const key of ['cpu','cuda']){
 const rec=JSON.parse(records('llama-'+key+'.json'))
 const {trials,flags}=rec
 assert.equal(rec.modelSha256,meta.hashes[0])
 const entry=schedule.find(x=>x[0]==='llama-'+key)
 assert.deepEqual(entry.slice(1),[rec.start,rec.end])
 assert.equal(trials.length,8)
 const mode=key==='cpu'?'cpu':'tensor'
 for(const [flag,value] of Object.entries({'-t':'12','-tb':'12','-np':'1','-ctk':mode==='cpu'?'f16':'f32','-ctv':mode==='cpu'?'f16':'f32','--device':mode==='cpu'?'none':'CUDA0'})){
    assert.equal(flags[flags.indexOf(flag)+1],value)
 }
 for(const [i,t] of trials.entries()){
   const q=runs.find(x=>x.backend===mode&&x.n===1&&x.r===t.r&&x.idx===t.idx)
   assert.equal(t.q,q.q)
   assert.deepEqual([t.r,t.idx,t.timings.cache_n,t.timings.prompt_n,t.timings.predicted_n],[i>>1,i%2,0,q.input,t.ids.length])
 }
 const xs=serverRuns[key]=trials.filter(x=>x.r&&x.idx===0)
 assert(xs.every(x=>x.ids.length===64&&x.stop==='limit'))
 const tps=median(xs.map(x=>64000/(x.timings.prompt_ms+x.timings.predicted_ms)))
 const decode=median(xs.map(x=>63000/x.timings.predicted_ms))
 const same=xs.filter(x=>sky(mode).some(y=>y.r===x.r&&String(y.ids)===String(x.ids))).length
 assert.deepEqual(references[key],{tps,decode,same})
 assert.equal(same,mode==='cpu'?0:3)
 if(mode==='cpu')for(const t of xs){
  const local=sky('cpu').find(x=>x.r===t.r)
  assert.equal(t.ids.findIndex((id,i)=>id!==local.ids[i]),37)
  assert(local.answer.includes('不同颜色')&&t.answer.includes('不同波长'))
 }
}
for(const d of ['termcn','termt4','termt8','termt12','termt16']){
  const data=records(d+'.txt')
  assert(data.includes('BENCH DONE')&&data.includes('SHA256 PASS'))
  assert(data.includes('INPUT ASCII editing PASS')&&data.includes('INPUT Pinyin PASS'))
  assert(!data.includes('PANIC'))
  const backend=d==='termcn'?'final':'vm'+d.slice(5)
  const tests=runs.filter(x=>x.backend===backend)
  assert.equal(tests.length,8)
  for(const result of tests.filter(x=>x.r>0))assert.deepEqual(result.ids,runs.find(x=>x.backend==='cpu'&&x.n===1&&x.r===result.r&&x.idx===result.idx).ids)
  for(const x of tests){
    assert(data.includes(['TEST',x.r,x.ids.length,...x.ts,x.us,x.q].join(' ')))
    assert(data.includes('IDS ['+x.ids.join(', ')+']'))
  }
}
assert(records('termram.txt').includes('insufficient-memory'))
assert(records('termuser.txt').includes('TERMINAL READY cpus=12'))
for(const f of ['README.md','README.en.md','BENCHMARK.md','BENCHMARK.en.md']){
 const content=fs.readFileSync(__dirname+'/../../'+f,'utf8')
 for(const [,link] of content.matchAll(/\]\(([^)]+)\)/g))if(!link.startsWith('https://'))assert(fs.existsSync(__dirname+'/../../'+link),link)
}
console.log('Verified',summaries.length,'summaries,',wide.length,'wide runs, guest traces, local llama.cpp timings and local README links.')


// Reconcile both editions with the measured Windows answers and viewer.
const {trials,summary}=require('./cpu8.cjs')
const loadPage=file=>fs.readFileSync(__dirname+'/'+file,'utf8').replaceAll('\r','')
const viewed=JSON.parse(loadPage('viewer.html').match(/^const data=(.*);$/m)[1])
const guest=trials.filter(x=>x.trial)
assert.equal(guest.length,24)
for(const t of guest){
 const idx=Number(t.q==='paper')
 const same=x=>x.r===t.trial&&x.idx===idx
 const ref=runs.find(x=>x.backend==='cpu'&&x.n===1&&same(x))
 const item=viewed.find(x=>x.backend===t.label&&same(x))
 assert.deepEqual(t.ids,ref.ids)
 assert.deepEqual(item.ids,t.ids)
 assert.equal(item.answer,ref.answer)
 assert.equal(item.us,t.elapsed*1e6/t.hz)
 assert.deepEqual(item.ts,[t.first*1e6/t.hz,t.last*1e6/t.hz])
}
const docs=['BENCHMARK.md','BENCHMARK.en.md'].map(name=>loadPage('../../'+name))
const metrics=summary.filter(x=>x.q==='sky').map(x=>[x.e2e,x.decode,summary.find(y=>x.name===y.name&&y.q==='paper').e2e])
for(const key of ['cpu','tensor']){
 const single=idx=>summaries.find(x=>x.backend===key&&x.n===1&&x.idx===idx)
 metrics.push([single(0).tps,single(0).decode,single(1).tps])
}
for(const doc of docs){
 for(const row of metrics)assert(doc.includes('| **'+row[0].toFixed(2)+'** | '+row[1].toFixed(2)+' | '+row[2].toFixed(2)+' |'))
 for(const img of ['windows-cpu','windows-gpu','aios-sky','aios-paper'])assert(doc.includes(img+'.png'))
}

const fmt=x=>x.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2,useGrouping:false})
const calc=loadPage('compare.html')
const nodes={}
const getNode=id=>nodes[id]??={style:{},value:id==='backend'?'cpu':'tps'}
require('node:vm').runInNewContext(calc.match(/<script>([\s\S]*?)<\/script>/)[1],{document:{getElementById:getNode},},{timeout:2000})
for(const mode of ['cpu','packed','tensor']){
 const ref=mode==='cpu'?'cpu':'cuda'
 const row=summaries.find(x=>x.backend===mode&&x.n===1&&x.idx===0)
 for(const metric of ['tps','decode']){
   nodes.backend.value=mode
   nodes.metric.value=metric
   nodes.backend.onchange()
   assert.equal(nodes.a.textContent,fmt(row[metric]))
   assert.equal(nodes.b.textContent,fmt(references[ref][metric]))
   assert.equal(nodes.delta.textContent,'+'+((row[metric]/references[ref][metric]-1)*100).toFixed(1)+'%')
 }
 const rates=sky(mode).map(x=>fmt(64e6/x.us))
 const compare=serverRuns[ref].map(x=>fmt(64000/(x.timings.prompt_ms+x.timings.predicted_ms)))
 for(const doc of docs)for(const line of [rates,compare])assert(doc.includes(line.join(' | ')))
}
for(const x of viewed.filter(t=>['cpu','tensor','packed','final'].includes(t.backend))){
 assert.deepEqual(x,runs.find(y=>y.backend===x.backend&&y.n===1&&y.r===x.r&&y.idx===x.idx))
}
console.log('Verified 24 matched guest trials, six comparison views and 16 llama.cpp responses.')
for(const [a,b,n,expected] of [['cpu','tensor',1,0],['packed','tensor',1,3],['packed','tensor',8,18]]){
 const answered=runs.filter(x=>x.backend===a&&x.n===n&&x.r>0&&(n>1||x.idx===0))
 assert.equal(answered.length,3*n)
 const exact=answered.filter(x=>runs.some(y=>y.backend===b&&y.n===n&&y.r===x.r&&y.idx===x.idx&&y.q===x.q&&String(y.ids)===String(x.ids)))
 assert.equal(exact.length,expected)
}
console.log('Verified CPU / GPU token agreement on the sky prompt and Packed / Tensor at eight requests.')

// Keep both short landing pages consistent with the published measurements.
for(const f of ['README.md','README.en.md']){
 const page=loadPage('../../'+f)
 assert.doesNotMatch(page,/<\/?(?:img|details|summary)\b/i)
 const images=[...page.matchAll(/^!\[[^\]]+\]\(docs\/benchmark\/([^)]+)\)$/gm)].map(m=>m[1])
 assert.deepEqual(images,['desktop.gif','classic.gif','windows-cpu.png','windows-gpu.png'],f)
 assert.equal(page.match(/^\|---/gm)?.length,1)
 const entries=page.split('\n').filter(line=>line.startsWith('| ')).slice(1)

 const delta=(x,ref)=>{
  const change=100*(x-ref)/ref
  return (change<0?'−':'+')+Math.abs(change).toFixed(1)+'%'
 }
 const value=(x,ref)=>fmt(x)+(ref?' ('+delta(x,ref)+')':'')
 const single=backend=>summaries.find(x=>x.backend===backend&&x.n===1&&x.idx===0)
 const eight=backend=>summaries.find(x=>x.backend===backend&&x.n===8)
 const cuda=references.cuda
 const compare=(index,numbers)=>{
  const cells=entries[index].replaceAll('**','').replaceAll(',','').split('|').slice(3,-1).map(x=>x.trim())
  assert.deepEqual(cells,numbers)
 }
 assert.equal(entries.length,7)
 for(let i=0;i<2;i++)compare(i,[fmt(metrics[i][0]),fmt(metrics[i][1]),'—','—'])
 const report=loadPage('../../'+f.replace('README','BENCHMARK'))
 assert.doesNotMatch(page+report,/历史|存档|估算|推演|archive|AIOS-Qwen-v|Janas-LLM|21\.66|17\.34/i)
 for(const [i,backend] of [[2,'cpu'],[4,'packed'],[5,'tensor']]){
  const row=single(backend),ref=backend==='cpu'?references.cpu:cuda
  compare(i,[value(row.tps,ref.tps),value(row.decode,ref.decode),fmt(eight(backend).tps),backend==='tensor'?fmt(median(wide.filter(x=>x.decode===128&&x.trial>0).map(x=>x.tps))):'—'])
  if(backend!=='packed'){
   assert(page.includes(delta(row.tps,ref.tps).slice(1)))
   for(const k of ['tps','decode'])assert(report.includes(delta(row[k],ref[k]).slice(1)))
  }
 }
 for(const [i,x] of [[3,references.cpu],[6,cuda]])compare(i,[fmt(x.tps),fmt(x.decode),'—','—'])
 for(const name of ['desktop','classic']){
  assert(page.includes('docs/benchmark/'+name+'.gif'))
  const gif=fs.readFileSync(__dirname+'/'+name+'.gif')
  assert.equal(gif.toString('ascii',0,6),'GIF89a')
  assert.equal(gif.readUInt16LE(6),1024)
  assert.equal(gif.readUInt16LE(8),768)
  assert(gif.includes('NETSCAPE2.0'))
 }
 for(const mode of ['cpu','gpu']){
  assert(page.includes('docs/benchmark/windows-'+mode+'.png'))
  const screen=records('windows-'+mode+'.txt')
  const counters=[...screen.matchAll(/Projection rows: CPU (\d+)  \/  GPU (\d+)/g)]
  assert.equal(counters.length,2)
  for(const [,cpu,gpu] of counters)assert(mode==='cpu'?Number(cpu)>0&&gpu==='0':Number(gpu)>0&&cpu==='0')
  for(const q of records('windows-questions.txt').trim().split('\n'))assert(screen.includes('You > '+q))
 }
}
console.log('Verified single-table READMEs, native console counters and both GIFs.')
