// Validate the isolated offline VMware replay and retain the actual guest text.
// These checks measure execution and state. They do not grade prose quality.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const read = require('./read.cjs')
const {scoreStep} = require('./score.cjs')
const {cases} = require('./aios-1500.json')
const [systemBatch, flowBatch] = process.argv.slice(2)

function completed(name) {
  assert.match(name, /^[a-z0-9-]+$/)
  const log = fs.readFileSync(path.resolve(__dirname, '../../dist/qa1500', name, 'guest.log'), 'utf8')
  assert.match(log, /AIOS QWEN SHA256 PASS/)
  assert.match(log, /AIOS INVENTORY ram=\d+ nic=0 /)
  assert.match(log, /stage=88 /)
  assert.doesNotMatch(log, /SELFTEST FAIL|stage=99 /)
  return read(name)
}

const questions = completed(systemBatch)
const steps = completed(flowBatch)
const scenarios = cases.filter(x => x.steps)
assert.equal(steps.length,1260)
let offset = 0
const flows = scenarios.map(c => {
  const actual = c.steps.map(expected => {
    const row = steps[offset++]
    assert.equal(row.id,c.id)
    for (const key of ['q','step','cont','want']) assert.deepEqual(row[key],expected[key])
    return scoreStep(row)
  })
  return {id:c.id, title:c.q, baselinePass:c.baseline.pass,
    passed:actual.every(s=>!s.issues.length), steps:actual}
})
assert.equal(offset,steps.length)
assert.equal(flows.length,200)
let recycled=0
const seen = new Set()
for (const r of questions) {
  assert(!seen.has(r.id))
  seen.add(r.id)
  const original=cases[r.id-1]
  assert.equal(r.q, original.q)
  if(!r.cont) recycled++
  const issues=[]
  if(r.panel!=='Chat' || r.ime || r.review || r.help) issues.push('界面状态改变')
  if(r.recycled!==recycled) issues.push('回收站计数异常')
  if(r.bytes>128) {
    if(r.submitted || !r.status.includes('128')) issues.push('未正确拒绝超长输入')
  } else {
    if(!r.submitted || r.sent!==r.bytes || !r.answer.trim()) issues.push('输入或回答缺失')
    if(r.cancelled || r.status.includes('本轮已停止')) issues.push('中断或未正常收尾')
    if(r.id<=900 && (r.tokens!==0 || r.status!=='本机处理完成')) issues.push('未直接完成本机查询')
    if(r.id<=200) {
      if(/(?:\d{1,3}\.){3}\d{1,3}|\beth\d+\b/i.test(r.answer)) issues.push('离线环境出现具体地址或网卡名')
      const host=/宿主机/.test(original.expect)
      if(host ? !r.answer.includes('无法读取宿主机') : !/未检测到|Offline|^无$|^没有$|^未分配$/.test(r.answer)) {
        issues.push('缺少离线或宿主机不可读说明')
      }
    }
  }
  r.issues=issues
}
for(let id=1;id<=1000;id++) assert(seen.has(id))
for(let id=1494;id<=1500;id++) assert(seen.has(id))
const summary={
  questions:questions.length, scenarios:flows.length, steps:steps.length,
  baselineScenariosPassed:flows.filter(x=>x.baselinePass).length,
  scenariosPassed:flows.filter(x=>x.passed).length,
  networkChecksPassed:questions.filter(x=>x.id<=200 && !x.issues.length).length,
  localChecksPassed:questions.filter(x=>x.id<=900 && !x.issues.length).length,
  conceptChecksPassed:questions.filter(x=>x.id>900 && x.id<=1000 && !x.issues.length).length,
  flaggedQuestions:questions.filter(x=>x.issues.length).map(x=>x.id),
  flaggedScenarios:flows.filter(x=>!x.passed).map(x=>x.id)
}
const report={
  notes:'场景按每一步原始断言判定。问答检查输入完整性、收尾、面板、输入法及回收站计数。前900题另查本机处理状态，网络题另查离线与宿主机边界。检查通过不代表语义、措辞及格式全部正确。',
  systemBatch, flowBatch, summary, questions, flows
}
const dest=path.resolve(__dirname,'../../../output',systemBatch+'-'+flowBatch+'-regression.json')
fs.writeFileSync(dest,JSON.stringify(report,null,2)+'\n')
console.log(dest,summary)
if(summary.flaggedQuestions.length || summary.flaggedScenarios.length) process.exitCode=1
