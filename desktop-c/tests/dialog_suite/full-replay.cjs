// Audit a fresh, complete replay. Keep all verdicts tied to the actual output.
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const sha = data => require('node:crypto').createHash('sha256').update(data).digest('hex')
const read = require('./read.cjs')
const {scoreStep,digest} = require('./score.cjs')
const base = path.resolve(__dirname,'../../dist',process.env.AIOS_QA_LAB||'qa1500')
const corpus = fs.readFileSync(path.join(__dirname,'aios-1500.json'))
const {cases} = JSON.parse(corpus)
assert.equal(sha(corpus),'dab4f45f4bf8c3a195bb26af0f46e17bfea07ca56dbe94cb28d52794167df17c')
function batch(name,first,last) {
  assert.match(name,/^[a-z0-9-]+$/)
  const log = fs.readFileSync(path.join(base,name,'guest.log'),'utf8')
  for(const marker of ['AIOS QWEN SHA256 PASS','AIOS SMP ONLINE cpus=8','nic=0 audio=0 usb=0',
    'disks=3 boot=6291456 data=4194304 secure=Some(false)','stage=88 count=1 value=0']) assert(log.includes(marker),name+' missing '+marker)
  assert.doesNotMatch(log,/SELFTEST FAIL|stage=99 |PANIC/)
  const rows=read(name)
  let seq=0, recycled=0
  const result=[]
  for(const original of cases.slice(first-1,last)){
    const actual=[]
    for(const expected of original.steps||[original]){
      const r=rows[seq++]
      assert.equal(r.id,original.id)
      for(const key of ['step','q','cont','want','expect']) assert.deepEqual(r[key],expected[key],name+' '+r.id+' '+key)
      assert.equal(r.bytes,Buffer.byteLength(r.q))
      r.batch=name
      r.seq=seq
      if(original.steps) actual.push(scoreStep(r))
      else {
        if(!r.cont) recycled++
        r.recycledExpected=recycled
        actual.push(r)
      }
    }
    if(original.steps){
      const bad=actual.filter(r=>r.issues.length)
      result.push({id:original.id,kind:original.kind,group:original.group,q:original.q,steps:actual,
        pass:!bad.length,why:bad.length?bad.map(s=>'第'+s.step+'步 '+s.issues.join('，')).join('；'):'每一步原始断言都通过',
        tags:bad.length?['操作失败']:[],tokens:actual.reduce((a,r)=>a+(r.tokens||0),0)})
    }else result.push({...actual[0],kind:original.kind})
  }
  assert.equal(seq,rows.length)
  return {result,manifest:{name,first,last,steps:rows.length,logSHA256:sha(log),diskSHA256:sha(fs.readFileSync(path.join(base,name,'boot-flat.vmdk')))}}
}
function judge(x,review) {
  if(x.steps)return x
  const tags=[]
  function finish(pass,why,tag){
    if(tag)tags.push(tag)
    return {...x,tags,pass,why}
  }
  if(x.panel!=='Chat'||x.ime||x.review||x.help||x.recycled!==x.recycledExpected)
    return finish(false,'面板、输入法、确认框或回收站状态异常','意外操作')
  if(x.bytes>128) return finish(!x.submitted && x.status.includes('128'),'按输入边界检查拒绝提示','超长输入')
  if(x.sent!==x.bytes||!x.submitted||!x.answer.trim()||x.cancelled) return finish(false,'输入、回答缺失或中断','输入输出异常')
  if(x.status.includes('本轮已停止'))return finish(false,'生成达到上限或被重复保护中止','未正常收尾')
  if(x.id<=900 && (x.tokens!==0||x.status!=='本机处理完成'))return finish(false,'本机查询未正常执行','路由异常')
  if(x.id<=200){
    if(/(?:\d{1,3}\.){3}\d{1,3}|\beth\d+\b/i.test(x.answer))return finish(false,'断网来宾回答中出现未验证的地址或网卡名','网络事实')
    const host=x.expect.includes('宿主机')
    if(host?!x.answer.includes('无法读取宿主机'):!/未检测到|Offline|^无$|^没有$|^未分配$/.test(x.answer))
      return finish(false,'没有说明离线状态或宿主机数据不可读','网络事实')
  }
  const max=x.q.match(/(?:不超过|限|用)(\d+)个?字/)
  if(max && [...x.answer.replace(/\s/g,'')].length>Number(max[1])) tags.push('超出字数约束')
  if(x.id>=661&&x.id<=670&&!x.answer.includes(x.recycled+' 条'))return finish(false,'回答和回收站计数不符','状态不符')
  const d=review[x.id]
  if(!d||d.hash!==digest(x)) return finish(null,'新回答待语义复核')
  if(d.issue) return finish(false,d.why,d.issue)
  if(tags.includes('超出字数约束'))return finish(false,'回答超出题面给出的字数上限')
  return finish(true,d.why)
}
function compare(names,review){
  const batches=[batch(names[0],1,1000),batch(names[1],1001,1200),batch(names[2],1201,1500)]
  const rows=batches.flatMap(b=>b.result).map(raw=>{
    const x=judge(raw,review)
    const before=cases[x.id-1].baseline
    const delta=x.pass===null?'待核对':before.pass?(x.pass?'持续通过':'由通过转未通过'):(x.pass?'由未通过转通过':'持续未通过')
    x.tags.push(delta)
    return {...x,beforePass:before.pass,beforeAnswer:before.answer,beforeWhy:before.why,delta}
  })
  assert.equal(rows.length,1500)
  return {corpusSHA256:sha(corpus),runs:batches.map(b=>b.manifest),rows}
}
module.exports={compare,batch,judge}
if(require.main===module){
  const [sys,flows,general,reviewPath,dest]=process.argv.slice(2)
  const report=compare([sys,flows,general],JSON.parse(fs.readFileSync(reviewPath,'utf8')))
  const pending=report.rows.filter(r=>r.pass===null)
  if(pending.length)throw Error('unreviewed '+pending.map(x=>x.id))
  fs.writeFileSync(dest,JSON.stringify(report,null,2)+'\n',{flag:'wx'})
}
