// Compare two complete milestones. Only a newly appended corpus may lack a prior score.
const fs=require('node:fs')
const path=require('node:path')
const assert=require('node:assert/strict')
const {createHash}=require('node:crypto')
const {gate}=require('./milestone.cjs')
const {scoreStep}=require('./score.cjs')

function readManifest(file) {
  const index=JSON.parse(fs.readFileSync(file))
  return Object.fromEntries(Object.entries(index).map(([k,name])=>
    [k,JSON.parse(fs.readFileSync(path.resolve(path.dirname(file),name)))]))
}

function checkExtension(key,report,cases,hash) {
  assert.equal(report.set,key)
  assert.equal(report.corpusSHA256,hash,'changed '+key)
  assert.match(report.logSHA256,/^[a-f0-9]{64}$/)
  assert.equal(report.rows.length,cases.length)
  let recycled=0
  for(const [i,c] of cases.entries()){
    const r=report.rows[i]
    assert.equal(r.id,c.id)
    assert.equal(typeof r.pass,'boolean')
    assert(r.why?.trim())
    const steps=c.steps||[c]
    const actual=c.steps?r.steps:[r]
    assert.equal(actual.length,steps.length)
    for(const [j,s] of steps.entries()){
      const a=actual[j]
      for(const k of ['q','step','want','expect','cont','setup'])assert.deepEqual(a[k],s[k])
      assert.equal(a.id,c.id)
      assert.equal(a.batch,report.batch)
      assert.equal(a.bytes,Buffer.byteLength(s.q))
    }
    if(c.steps){
      assert.equal(r.pass,actual.every(a=>!scoreStep(a).issues.length))
    }else{
      if(!r.cont)recycled++
      if(r.pass){
        assert(r.submitted&&r.sent===r.bytes&&r.answer.trim()&&!r.cancelled&&!r.status.includes('本轮已停止'))
        assert(r.panel==='Chat'&&!r.ime&&!r.review&&!r.help&&r.recycled===recycled)
      }
    }
  }
}

function compareAll(old,next) {
  const sets=fs.readdirSync(__dirname).filter(f=>/^holdout-\d{3}\.json$/.test(f)).sort().map(f=>path.basename(f,'.json'))
  const report=compareReports(old,next,sets)
  const added=sets.filter(key=>!old[key])
  const random=added.filter(key=>{
    const data=JSON.parse(fs.readFileSync(path.join(__dirname,key+'.json')))
    return data.mode==='random'&&Number.isInteger(data.seed)&&data.cases.length>0
  })
  assert(random.length,'a fresh seeded random batch is required for each milestone')
  return {...report,random}
}

// Historical tests use the exact corpus inventory available at the time.
// The milestone CLI always discovers every current file in compareAll.
function compareReports(old,next,sets) {
  const required=['fixed',...sets]
  assert.deepEqual(Object.keys(next).sort(),required,'incomplete milestone')
  assert.deepEqual(Object.keys(old).sort(),required.slice(0,Object.keys(old).length),'invalid previous manifest')
  const fixed=gate(old.fixed,next.fixed)
  const regressed=[...fixed.regressed],recovered=[...fixed.recovered],remaining=[...fixed.remaining]
  let n=1500
  const scores={fixed:{n,passed:fixed.passed}}
  for(const key of sets){
    const source=fs.readFileSync(path.join(__dirname,key+'.json'))
    const hash=createHash('sha256').update(source).digest('hex')
    const {cases}=JSON.parse(source)
    const prev=old[key],now=next[key]
    checkExtension(key,now,cases,hash)
    if(prev){
      checkExtension(key,prev,cases,hash)
      assert.notEqual(now.batch,prev.batch,'reused batch '+key)
      assert.notEqual(now.logSHA256,prev.logSHA256,'reused log '+key)
    }
    scores[key]={firstRun:!prev,n:cases.length,passed:now.rows.filter(r=>r.pass).length}
    for(const [i,r] of now.rows.entries()){
      assert.equal(r.id,++n,'duplicate or missing ID')
      if(!r.pass)remaining.push(r.id)
      if(!prev)continue
      if(prev.rows[i].pass&&!r.pass)regressed.push(r.id)
      if(!prev.rows[i].pass&&r.pass)recovered.push(r.id)
    }
  }
  return {scores,n,passed:n-remaining.length,regressed,recovered,remaining,noNewFailures:!regressed.length}
}

module.exports={compareAll,readManifest,compareReports}
if(require.main===module){
  const [old,next]=process.argv.slice(2).map(readManifest)
  const report=compareAll(old,next)
  console.log(JSON.stringify(report,null,2))
  if(!report.noNewFailures)process.exitCode=1
}
