'use strict';
// Keep GPU-only reports strict. A side path additionally needs the exact
// native build, device route audit, per-layer split counts and true totals.
const assert=require('node:assert/strict');
const fields=['assist','admission','exchangeMode','exchangeGroups','mergeGroups','shortGroups','activeFloor','assistLists','sideLayers','sideReads','sideJobs','sideMax','sideBusy',
 'sideWait','sideCompute','preAssist','preMatch','preWords','sideMatch','sideWords','native','cacheDispatch','rankCalls',
 'graphLists','graphBatches','graphSteps','headGroups','headItems','retireMode','borrowSteps','borrowSlots','endPages','retired','rowMode','divided','tiles',
 'handoff','handJobs','workerSpin','adaptWidth','narrowGroups','interGroups','preNarrow','preInter','observeSide','deviceHz','quotaMode','quotaStage',
 'wakeMode','prearm','parked','spinUsed','checkWall','adaptiveRule','used0','used1','used2','used3','used4',
 'stripIn','stripOut','stripCalls','stripWaves','matrixMode','matrixBlocks','matrixItems','matrixDispatch','parallelExp','expUses','expStage','tileDowns','tilePacks'];
const plans=new Map([
 [309,(p)=>[69,8,p]],
 [311,(p)=>[70,4,p===4?1:p?3:0]],
 [312,(p)=>[107,4,p>=2?3:0]],
 [313,(p)=>[114,4,p>=2?3:0]],
 [314,(p)=>[107,p?5-p:17,p?3:0]],
 [315,(p)=>[107,1,p?3:0]],
 [317,()=>[107,1,3]],
 [318,p=>[107,[17,4,2,1][p],p?3:0]],
 [320,()=>[107,1,3]],
 [322,p=>[114,[4,4,2,2,1,1][p],3]],
 [323,()=>[108,1,3]],
 [324,()=>[107,1,3]],
 [326,()=>[107,1,3]],
 [327,p=>[119,1,p>=2?3:0]],
 [328,p=>[119,p&1?2:4,3]],
 [330,()=>[120,2,3]],
 [331,()=>[121,2,3]]
]);
function checkAssist(exe,header,m,times,inputLengths){
 const build=/^output\/aios-v2-q4-accelerated\/[0-9a-f]{20}\/aios-v2\.exe$/.test(exe)?318:Number(exe.match(/aios-lab-0(\d+)-q4\//)?.[1]);
 const plan=plans.get(build);
 if(!plan){
  assert.equal(m.helpers,0,'unverified host calculation');
  for(const k of ['assist','sideJobs','sideReads','preAssist','assistLists'])assert.equal(m[k],undefined,k);
  return;
 }
 const p=m.policy;
 assert(Number.isInteger(p)&&p>=0&&p<=([317,326].includes(build)?1:[322,323,330].includes(build)?5:[311,314].includes(build)?4:3));
 const [stages,floor,mode]=plan(p);
 assert(header.includes('int16_group=32 stages='+stages+' original_stages=38'));
 assert.equal(m.native,1);assert.equal(m.resGraph,1);assert.equal(m.audited,1);assert.equal(m.groupLimit,16);
 assert.equal(m.clocked,0);assert.equal(m.precision,0);assert.equal(m.phases,1);
 assert.equal(m.assist,mode);assert.equal(m.helpers,mode&&m.width>=floor?13:0);
 if(build===311)assert.equal(m.admission,p);
 if([314,318,322,328,330,331].includes(build))assert.equal(m.activeFloor,floor);
 if(build===317||build===326){assert.equal(m.observeSide,p);assert(Number.isSafeInteger(m.deviceHz)&&m.deviceHz>0);}
 if(build===323){assert.equal(m.quotaMode,p);assert.equal(m.quotaStage,p?107:103);}
 if(build===320){
  assert.equal(m.handoff,p);assert.equal(m.handJobs,p?m.sideJobs:0);
  assert.equal(m.workerSpin,[0,0,80,240][p]);
 }
 if(build===315){
  assert.equal(m.rowMode,p);
  for(const k of ['divided','tiles'])assert(Number.isInteger(m[k])&&m[k]>=0);
  assert(m.divided<=m.sideJobs&&m.tiles>=2*m.divided&&m.tiles<=8*m.divided);
  if(p<2)assert.equal(m.divided,0);if(p===2)assert.equal(m.tiles,2*m.divided);
 }
 if(build===313)assert.equal(m.retireMode,(p&1)?3:0);
 const cycles=Math.max(...times.map(t=>t.length-1));
 const counts=Array.from({length:cycles},(_,i)=>times.filter(t=>t.length>i+1).length);
 const split=counts.filter(n=>mode&&n>=floor);
 if(build===324){
  assert.equal(m.wakeMode,p);assert.equal(m.prearm,p===1?m.sideLayers:0);
  for(const k of ["parked","spinUsed"])assert(Number.isInteger(m[k])&&m[k]>=0&&m[k]<=m.sideLayers);
  if(p===1)assert.equal(m.parked,m.sideLayers);if(p<2)assert.equal(m.checkWall+m.spinUsed,0);
  assert(m.checkWall>=0&&m.checkWall<=m.sideWait+0.001);
 }
 if(build===331){
  const layers=40*counts.filter(n=>n>=2).length;
  assert.equal(m.exchangeMode,p);assert.equal(m.exchangeGroups,p&1?layers:0);
  assert.equal(m.mergeGroups,p&2?layers:0);assert.equal(m.shortGroups,p===3?layers:0);
 }
 if(build===330){
  const expected=[0,0,0,0,0];
  for(const n of split)expected[p<5?p:n>=12?3:n>=6?2:4]++;
  assert.equal(m.adaptiveRule,p);assert.deepEqual([m.used0,m.used1,m.used2,m.used3,m.used4],expected);
 }
 if([327,328,330,331].includes(build)){
  const enhanced=build===327?p&1:build===328?p>>1:1;
  const multi=counts.filter(n=>n>=2),singles=cycles-multi.length;
  assert.equal(m.stripIn,enhanced);assert.equal(m.stripOut,enhanced);
  assert.equal(m.stripCalls,enhanced*singles*80);
  assert.equal(m.stripWaves,enhanced*singles*(772*30+576*10+128*40));
  assert.equal(m.matrixMode,2*enhanced);assert.equal(m.matrixBlocks,80*enhanced*multi.length);
  assert.equal(m.matrixItems,80*enhanced*multi.reduce((s,n)=>s+n,0));
  assert.equal(m.matrixDispatch,80*enhanced*multi.reduce((s,n)=>s+1+(n&1),0));
  assert.equal(m.parallelExp,enhanced);assert.equal(m.expStage,enhanced?30:25);
  assert.equal(m.expUses,10*enhanced*cycles);
 }
 if([322,328,330,331].includes(build)){
  const adapt=build===322?p>0&&p<5:build===328?!!(p&1):true;
  const inputs=Array.from({length:Math.max(...inputLengths)},(_,i)=>inputLengths.filter(n=>n>i).length);
  const narrow=n=>(adapt?n:m.width)<=2,inter=n=>adapt?n>=12:m.width===16;
  assert.equal(m.adaptWidth,+adapt);if(build===322)assert.equal(m.retireMode,p===3?3:0);
  assert.equal(m.narrowGroups,counts.filter(narrow).length);assert.equal(m.interGroups,counts.filter(inter).length);
  assert.equal(m.preNarrow,inputs.filter(narrow).length);assert.equal(m.preInter,inputs.filter(inter).length);
  assert.equal(m.tileDowns,80*(m.narrowGroups+m.preNarrow));assert.equal(m.tilePacks,m.tileDowns);
 }
 if(build===313||build===322){
  const expired=counts.map(n=>n<floor&&m.retireMode?m.width-n:0);
  assert.equal(m.borrowSteps,expired.filter(n=>n>0).length);
  assert.equal(m.borrowSlots,expired.reduce((s,n)=>s+n,0));
  assert.equal(m.retired,expired.at(-1)??0);
  const base=Number(header.match(/page_count=(\d+)/)[1]);
  assert.equal(m.endPages,base+m.retired);
 }
 assert.equal(m.steps,counts.reduce((s,n)=>s+n,0));
 const prompt=inputLengths.reduce((s,n)=>s+n,0);
 assert.equal(m.q4_output,40*(prompt+m.steps));
 assert.equal(m.q4_router,m.q4_output);
 assert.equal(m.graphSteps,m.steps);
 assert.equal(m.graphLists,cycles);assert.equal(m.graphBatches,cycles);
 assert.equal(m.rankCalls,40*cycles);assert.equal(m.cacheDispatch,40*cycles);
 assert.equal(m.sideLayers,40*split.length);
 assert.equal(m.assistLists,2*m.sideLayers);
 assert.equal(m.dispatchLists,2*cycles+m.assistLists);
 for(const k of ['sideJobs','sideReads','sideBusy','sideMax','preAssist','preMatch','preWords','sideMatch','sideWords'])
  assert(Number.isSafeInteger(m[k])&&m[k]>=0,k);
 for(const k of ['sideWait','sideCompute'])assert(Number.isFinite(m[k])&&m[k]>=0,k);
 assert(m.sideMax<=8*m.width&&m.sideMax<=m.sideJobs&&m.sideBusy<=m.sideLayers);
 assert(m.sideReads<=Math.min(m.requests,320*split.reduce((s,n)=>s+n,0)));
 assert(m.sideJobs<=m.sideReads);if(mode!==2)assert.equal(m.sideJobs,m.sideReads);
 assert(m.sideJobs<=m.sideMax*m.sideLayers);
 if(!m.helpers)assert.equal(m.preAssist,0);
 assert(m.preAssist<=320*prompt);
 assert.equal(m.preMatch,mode===1?m.preAssist:0);assert.equal(m.preWords,3344*m.preMatch);
 assert.equal(m.sideMatch,mode===1?m.sideJobs:0);assert.equal(m.sideWords,3344*m.sideMatch);
 return {build,floor,mode,helpers:m.helpers};
}
function summary(rows){
 if(!rows.some(r=>r.assist!==undefined))return undefined;
 const sum=k=>rows.reduce((s,r)=>s+r[k],0);
 const routes=320*sum('steps'),jobs=sum('sideJobs');
 return {threads:Math.max(...rows.map(r=>r.helpers)),jobs,routes,
  percent:100*jobs/routes,extra:sum('assistLists'),cpu:sum('decode_cpu_ms')/sum('steps'),
  verified:sum('sideWords')+sum('preWords')};
}
module.exports={fields,checkAssist,summary};
