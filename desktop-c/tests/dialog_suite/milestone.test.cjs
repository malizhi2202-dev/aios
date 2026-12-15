const assert=require('node:assert/strict')
const path=require('node:path')
const {gate,validate}=require('./milestone.cjs')
const read=name=>require(path.resolve(process.argv[2],name+'.json'))
const before=read('round1')
const after=read('round2')
const summary=gate(before,after)
assert.equal(summary.noNewFailures,false)
assert.equal(summary.passed,1447)
assert.deepEqual(summary.regressed,[1220,1266,1268,1276,1291,1427,1441,1446,1488,1489])
assert.throws(()=>gate(before,before),/fresh batch/)
for (const alter of [
  r=>r.rows.pop(),
  r=>r.rows[1000].steps.pop(),
  r=>r.rows[999].id=1,
  r=>r.rows[0].pass=null,
  r=>r.rows[899].q='changed',
  r=>r.rows[1000].steps[0].want={},
  r=>r.rows[1000].steps[0].panel='invalid',
  r=>r.rows[4].recycled=999,
  r=>r.rows[0].sent=0,
  r=>r.corpusSHA256='invalid'
]) {
  const damaged=structuredClone(after)
  alter(damaged)
  assert.throws(()=>validate(damaged))
}
console.log('PASS: real regressions, incomplete runs, repeated runs, changed inputs, state, scoring and step assertions.')

const {compareAll:liveGate,compareReports,readManifest}=require('./all-sets.cjs')
const compareAll=(before,after)=>compareReports(before,after,['holdout-001','holdout-002'])
const manifest=n=>readManifest(path.resolve(process.argv[2],'manifest-'+n+'.json'))
const prev=manifest(3),current=manifest(4)
assert.throws(()=>liveGate(prev,current),/incomplete milestone/)
const result=compareAll(prev,current)
assert.equal(result.n,1700)
assert.equal(result.scores['holdout-002'].firstRun,true)
assert.equal(result.scores['holdout-001'].firstRun,false)
assert.deepEqual(result.regressed,[])
for(const damage of [
  x=>delete x['holdout-001'],
  x=>delete x['holdout-002'],
  x=>x['holdout-002'].rows.pop(),
  x=>x['holdout-001'].rows.at(-1).steps.pop(),
  x=>x['holdout-001'].logSHA256=prev['holdout-001'].logSHA256,
  x=>x['holdout-002'].rows[0].q='edited'
]){
  const copy=structuredClone(current)
  damage(copy)
  assert.throws(()=>compareAll(prev,copy))
}
const extra=current['holdout-001'].rows.find((r,i)=>!r.steps&&r.pass&&prev['holdout-001'].rows[i].pass)
extra.pass=false
assert.deepEqual(compareAll(prev,current).regressed,[extra.id])
console.log('PASS: missing extensions, partial scenes, changed prompts, reused logs and new extension regressions.')
