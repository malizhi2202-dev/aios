// Only load frozen inputs here. Never import this module from the guest.
const fs=require('node:fs')
const path=require('node:path')
const crypto=require('node:crypto')
const assert=require('node:assert/strict')
const {digest,scoreStep}=require('./score.cjs')
const read=require('./read.cjs')
const sha=b=>crypto.createHash('sha256').update(b).digest('hex')

function assess(set,batch,review) {
  assert.match(set,/^holdout-\d{3}$/)
  assert.match(batch,/^flow[a-z0-9-]*$/)
  const source=fs.readFileSync(path.join(__dirname,set+'.json'))
  const {cases}=JSON.parse(source)
  const log=fs.readFileSync(path.resolve(__dirname,'../../dist',process.env.AIOS_QA_LAB||'qa1500',batch,'guest.log'),'utf8')
  for(const text of ['AIOS QWEN SHA256 PASS','stage=88 count=1 value=0','nic=0 audio=0 usb=0']) assert(log.includes(text),text)
  assert.doesNotMatch(log,/SELFTEST FAIL|stage=99 |PANIC/)
  const live=read(batch)
  let n=0, recycled=0
  const rows=cases.map(c=>{
    const actual=(c.steps||[c]).map(spec=>{
      const r=live[n++]
      assert.equal(r.id,c.id)
      for(const key of ['q','cont','step','want','expect','setup'])assert.deepEqual(r[key],spec[key])
      assert.equal(r.bytes,Buffer.byteLength(r.q))
      return {...r,batch,seq:n}
    })
    if(c.steps){
      const steps=actual.map(scoreStep)
      const failures=steps.filter(s=>s.issues.length)
      return {...c,steps,pass:!failures.length,why:failures.map(s=>'第'+s.step+'步 '+s.issues.join('、')).join('；')||'所有步骤断言通过',tags:failures.length?['操作失败']:[]}
    }
    const x={...c,...actual[0]}
    if(!x.cont)recycled++
    const fail=(issue,why)=>({...x,pass:false,tags:[issue],why})
    if(x.recycled!==recycled||x.panel!=='Chat'||x.ime||x.review||x.help)
      return fail('意外操作','只读提问改变了窗口、输入法、确认框或回收站计数')
    if(!x.submitted || x.sent!==x.bytes || x.cancelled || !x.answer.trim() || x.status.includes('本轮已停止'))
      return fail('未正常收尾','未完整提交、生成被中止或回答缺失')
    const d=review[x.id]
    if(!d||d.hash!==digest(x))throw Error('unreviewed answer #'+x.id)
    if(d.issue)return fail(d.issue,d.why)
    return {...x,pass:true,tags:[],why:d.why}
  })
  assert.equal(n,live.length)
  const summary=[...new Set(rows.map(x=>x.kind))].map(kind=>{
    const group=rows.filter(x=>x.kind===kind)
    return {kind,n:group.length,passed:group.filter(x=>x.pass).length}
  })
  return {set,batch,corpusSHA256:sha(source),logSHA256:sha(log),summary,rows}
}

if(require.main===module){
  const [set,batch,review,dest,previous]=process.argv.slice(2)
  const report=assess(set,batch,JSON.parse(fs.readFileSync(review,'utf8')))
  if(previous){
    const old=JSON.parse(fs.readFileSync(previous,'utf8'))
    assert.equal(old.corpusSHA256,report.corpusSHA256)
    assert.notEqual(old.batch,report.batch)
    assert.equal(old.rows.length,report.rows.length)
    report.regressed=[]
    report.rows.forEach((x,i)=>{
      const prev=old.rows[i]
      assert.equal(prev.id,x.id)
      assert.equal(typeof prev.pass,'boolean')
      if(prev.pass&&!x.pass)report.regressed.push(x.id)
    })
    if(report.regressed.length)process.exitCode=1
  }
  fs.writeFileSync(dest,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
  console.log(report.summary,report.regressed||[])
}
module.exports=assess
