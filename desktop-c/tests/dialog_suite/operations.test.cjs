// Negative controls against real, in-memory copies only. The supplied reports stay read-only.
const assert=require('node:assert/strict')
const {readManifest,compareAll}=require('./all-sets.cjs')
const {scoreStep}=require('./score.cjs')
const [old,current]=process.argv.slice(2).map(readManifest)
const baseline=compareAll(old,current)
const newRandom=baseline.random.at(-1)
assert(newRandom)
const example=current[newRandom]
assert.equal(baseline.n,Object.values(current).reduce((n,g)=>n+g.rows.length,0))
const changed={...current}
delete changed[newRandom]
assert.throws(()=>compareAll(old,changed),/incomplete milestone/)
assert.throws(()=>compareAll(old,{...current,[newRandom]:{...example,rows:example.rows.slice(1)}}))
const previousKey=Object.keys(old).find(key=>key!=='fixed')
if(previousKey){
  const batch={...current[previousKey],logSHA256:old[previousKey].logSHA256}
  assert.throws(()=>compareAll(old,{...current,[previousKey]:batch}),/reused log/)
}
// Move the real current extensions into a hypothetical previous manifest, keeping
// the original fixed baseline; reject a replay even when old batch IDs change.
const cloned={fixed:old.fixed}
for(const [k,v] of Object.entries(current)){
 if(k==='fixed')continue
 cloned[k]={...v,batch:'flow-previous-'+k,logSHA256:'0'.repeat(64)}
 cloned[k].rows=v.rows.map(row=>{
   if(!row.steps)return {...row,batch:cloned[k].batch}
   return {...row,steps:row.steps.map(s=>({...s,batch:cloned[k].batch}))}
 })
}
assert.throws(()=>compareAll(cloned,current),/fresh seeded random batch/)
const all=Object.values(current).flatMap(g=>g.rows.flatMap(r=>r.steps||[])).filter(s=>!s.issues.length)
for(const [name,pick,corrupt] of [
 ['wrong start',s=>s.setup,s=>s.initialPanel='invalid'],
 ['missing transition',s=>s.want.trace?.length,s=>s.trace=[]],
 ['window stayed open',s=>s.want.closed,s=>s.openMask|=1<<s.want.closed],
 ['hidden terminal',s=>s.want.terminalVisible,s=>s.terminalVisible=false],
 ['wrong folder name',s=>s.want.draft,s=>s.draft='/wrong-name'],
 ['wrong split',s=>s.want.split,s=>s.split=0],
 ['lost confirmation',s=>s.want.review,s=>s.review=false],
 ['changed output',s=>s.want.exact,s=>s.answer='altered']
]){
 const step=structuredClone(all.find(pick))
 assert(step,name)
 corrupt(step)
 assert(scoreStep(step).issues.length,name)
}
console.log('Verified mandatory fresh and historical batches, log identity, and eight negative step controls.')