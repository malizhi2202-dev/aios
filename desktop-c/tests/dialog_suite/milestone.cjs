// A milestone is eligible only after the frozen suite has been rerun.
// A higher aggregate score can never compensate for an individual regression.
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const {createHash} = require('node:crypto')
const {scoreStep,digest} = require('./score.cjs')
const {judge} = require('./full-replay.cjs')
const corpus = fs.readFileSync(path.join(__dirname,'aios-1500.json'))
const hash = createHash('sha256').update(corpus).digest('hex')
const {cases} = JSON.parse(corpus)

function validate(report) {
  assert.equal(report.corpusSHA256,hash,'wrong corpus')
  assert.equal(report.rows.length,1500,'incomplete run')
  assert.deepEqual(report.runs.map(b=>[b.first,b.last,b.steps]),[[1,1000,1000],[1001,1200,1260],[1201,1500,300]])
  for(const b of report.runs){
    assert.match(b.logSHA256,/^[a-f0-9]{64}$/)
    assert.match(b.diskSHA256,/^[a-f0-9]{64}$/)
  }
  let recycled=0
  for(const [i,row] of report.rows.entries()) {
    const c=cases[i]
    assert.equal(row.id,c.id,'missing or duplicate id')
    assert.equal(row.q,c.q)
    assert.equal(typeof row.pass,'boolean','unreviewed #'+c.id)
    assert(row.why?.trim(),'missing reason #'+c.id)
    if(c.steps) {
      assert.equal(row.steps.length,c.steps.length)
      let passed=true
      for(const [k,r] of row.steps.entries()){
        for(const key of ['q','step','want','cont'])assert.deepEqual(r[key],c.steps[k][key])
        if(scoreStep(r).issues.length)passed=false
      }
      assert.equal(row.pass,passed,'inconsistent scene verdict #'+c.id)
    } else {
      assert(!row.steps)
      assert.equal(row.cont,c.cont)
      assert.equal(row.expect,c.expect)
      if(i===1200)recycled=0
      if(!row.cont)recycled++
      assert.equal(row.recycledExpected,recycled)
      assert.equal(row.bytes,Buffer.byteLength(c.q))
      if(row.pass)assert.equal(judge(row,{[c.id]:{hash:digest(row),why:row.why}}).pass,true,'invalid pass #'+c.id)
    }
  }
}

function gate(previous,candidate) {
  validate(previous)
  validate(candidate)
  for(const [i,b] of candidate.runs.entries()){
    assert.notEqual(b.name,previous.runs[i].name,'use a fresh batch for every milestone')
    assert.notEqual(b.logSHA256,previous.runs[i].logSHA256,'reused log for '+b.name)
  }
  const regressed=[],recovered=[],remaining=[]
  for(const [i,r] of candidate.rows.entries()){
    const old=previous.rows[i]
    if(old.pass&&!r.pass)regressed.push(r.id)
    if(!old.pass&&r.pass)recovered.push(r.id)
    if(!r.pass)remaining.push(r.id)
  }
  return {noNewFailures:regressed.length===0,passed:1500-remaining.length,failed:remaining.length,
    regressed,recovered,remaining}
}
module.exports={gate,validate}
if(require.main===module){
  const reports=process.argv.slice(2).map(file=>JSON.parse(fs.readFileSync(file,'utf8')))
  assert.equal(reports.length,2,'usage: node milestone.cjs previous.json candidate.json')
  const summary=gate(...reports)
  console.log(JSON.stringify(summary,null,2))
  if(!summary.noNewFailures)process.exitCode=1
}
