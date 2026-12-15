// Validate the exported JSON and exercise the offline report's JS without a web server.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict')
const comparison=!!process.argv[2]
const root=comparison?path.resolve(process.argv[2]):path.resolve(__dirname,'../../../output/qa1500-20261215')
const html=fs.readFileSync(path.join(root,'index.html'),'utf8')
const nodes={}
function node(){return {value:'',textContent:'',children:[],replaceChildren(){this.value=''},add(){},appendChild(x){this.children.push(x)},scrollIntoView(){}}}
function get(id){return nodes[id]??=node()}
get('results').textContent=html.split('type="application/json">')[1].split('</script>')[0]
const ctx={document:{getElementById:get,createElement:node},Option:class{}}
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],ctx)
const rows=JSON.parse(get('results').textContent)
if(comparison){
  const last=require(path.join(root,'round4.json')).rows
  const third=require(path.join(root,'round3.json')).rows
  const middle=require(path.join(root,'round2.json')).rows
  const first=require(path.join(root,'round1.json')).rows
  const meta=require(path.join(root,'summary.json'))
  assert.equal(last.length,rows.length)
  assert.equal(meta.metrics[0].last,rows.filter(x=>x.pass).length)
  for(const [i,r] of rows.entries()){
    assert.equal(r.id,i+1)
    assert.equal(r.initialAnswer,first[i].answer)
    assert.equal(r.initialPass,first[i].pass)
    assert.equal(r.thirdPass,third[i].pass)
    assert.equal(r.thirdAnswer,third[i].answer)
    assert.equal(r.secondPass,middle[i].pass)
    assert.equal(r.secondAnswer,middle[i].answer)
    assert.equal(r.answer,last[i].answer)
    assert.equal(r.pass,last[i].pass)
  }
  for(const tag of ['较首轮退步','较首轮修复','仍未通过','较第二轮退步','较第二轮修复','较第三轮修复','较第三轮退步']){
    ctx.byTag(tag)
    assert(get('count').textContent.includes('筛选到 '+rows.filter(r=>r.tags.includes(tag)).length+' 项'))
  }
}else assert.deepEqual(rows,require(path.join(root,'results.json')))
assert.equal(rows.length,1500)
assert.equal(get('totals').children.length,4)
for(let row of rows){
  assert.equal(typeof row.pass,'boolean')
  if(row.steps)assert.equal(row.pass,row.steps.every(s=>!s.issues.length))
  for(const s of row.steps||[row]){
    assert.equal(Buffer.byteLength(s.q),s.bytes)
    assert(!s.answer.includes('\ufffd')&&!s.status.includes('\ufffd'))
  }
}
for(let i of [1,101,1002,1003,1500]){ctx.pick(i);assert(get('list').innerHTML.includes('<details open>'));assert(get('list').innerHTML.includes('#'+i+'</span>'))}
ctx.reset();get('kind').value='操作场景';get('kind').oninput();get('pass').value='未通过';get('pass').oninput()
const failedFlows=rows.filter(x=>x.steps&&!x.pass).length
assert(get('count').textContent.includes('筛选到 '+failedFlows+' 项'))
ctx.reset()
get('next').onclick();assert.equal(get('where').textContent,'2 / 60')
ctx.reset();get('search').value='网卡';get('search').oninput()
assert(get('list').innerHTML.includes('本机网卡'))
console.log('Verified data, IDs, text encoding, stage assertions, report search, filters and pagination.')

if(comparison && fs.existsSync(path.join(root,'holdout.html'))){
  const ext=fs.readFileSync(path.join(root,'holdout.html'),'utf8')
  const first=require(path.join(root,'holdout.json')).rows
  const second=require(path.join(root,'holdout-replay.json')).rows
  const data=ext.split('type="application/json">')[1].split('</script>')[0]
  const extra=JSON.parse(data)
  assert.equal(extra.length,150)
  for(const [i,r] of extra.entries()){
    assert.equal(r.id,1501+i)
    assert.equal(r.oldPass,first[i].pass)
    assert.equal(r.oldAnswer,first[i].answer)
    assert.equal(r.answer,second[i].answer)
    assert.equal(r.pass,second[i].pass)
  }
  get('results').textContent=data
  const page={document:ctx.document,Option:ctx.Option}
  vm.runInNewContext(ext.split('<script>')[1].split('</script>')[0],page)
  for(let i of [1501,1610,1639,1650]){page.pick(i);assert(get('list').innerHTML.includes('#'+i+'</span>'))}
  console.log('Verified independent extension and follow-up replay.')
}

if(comparison && fs.existsSync(path.join(root,'blind.html'))){
  const ext=fs.readFileSync(path.join(root,'blind.html'),'utf8')
  const data=ext.split('type="application/json">')[1].split('</script>')[0]
  const extra=JSON.parse(data)
  assert.deepEqual(extra,require(path.join(root,'blind.json')).rows)
  assert.equal(extra.length,50)
  get('results').textContent=data
  const page={document:ctx.document,Option:ctx.Option}
  vm.runInNewContext(ext.split('<script>')[1].split('</script>')[0],page)
  for(let i of [1651,1690,1700]){page.pick(i);assert(get('list').innerHTML.includes('#'+i+'</span>'))}
  console.log('Verified fresh set 002.')
}
