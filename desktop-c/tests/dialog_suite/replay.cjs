// Expand the frozen single-file corpus for the instrumented guest.
// Do not use baseline answers or verdicts as input.
const fs = require('node:fs')
const path = require('node:path')
const cases = [...require('./aios-1500.json').cases]
const root = path.resolve(__dirname,'../../dist',process.env.AIOS_QA_LAB||'qa1500')
const [name, ...ranges] = process.argv.slice(2)
if (!/^[a-z0-9-]+$/.test(name || '') || !ranges.length) {
  throw Error('node replay.cjs BATCH START-END [START-END ...]')
}
if (cases.length !== 1500 || cases.some((x,i) => x.id !== i+1) ||
    cases.reduce((n,c) => n+(c.steps?.length || 0),0) !== 1260) throw Error('invalid corpus')
// Extension sets stay separate from the original denominator. The filenames
// are ordered, and every new set continues the prior IDs without renumbering.
for(const file of fs.readdirSync(__dirname).filter(f=>/^holdout-\d{3}\.json$/.test(f)).sort()){
  const extension=JSON.parse(fs.readFileSync(path.join(__dirname,file),'utf8'))
  for(const row of extension.cases){
    if(row.id!==cases.length+1)throw Error('non-contiguous ID in '+file)
    cases.push(row)
  }
}
const selected = new Set()
for (const range of ranges) {
  if (!/^\d+(-\d+)?$/.test(range)) throw Error(range)
  const [start, end=start] = range.split('-').map(Number)
  if (start<1 || start>end || end>cases.length) throw Error(range)
  for (let i=start; i<=end; i++) selected.add(i)
}
const rows = []
for (const {id, group, q, cont, expect, steps} of cases) {
  if (!selected.has(id)) continue
  if (steps) {
    if (!name.startsWith('flow')) throw Error('panel trace requires a flow* batch')
    for (const {step,q,cont,want,setup} of steps) rows.push({id, group, title:cases[id-1].q, step,q,cont,want,setup})
  } else {
    rows.push({id,group,q,cont:cont && selected.has(id-1),expect})
  }
}
fs.writeFileSync(path.join(root,name+'.json'),JSON.stringify(rows,null,2),{flag:'wx'})
console.log(selected.size, 'cases,', rows.length, 'steps')
