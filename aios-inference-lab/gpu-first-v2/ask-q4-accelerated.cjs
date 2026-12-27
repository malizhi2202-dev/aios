'use strict';
// AIOS GPU-First V2. The GPU places experts. Optional CPU helpers run only
// those cold slots the GPU explicitly marks for bypass. No engine fallback.
const {spawnSync}=require('node:child_process');
const {freemem}=require('node:os');
const {performance}=require('node:perf_hooks');
const assert=require('node:assert/strict');
const {layout,inspect}=require('./q4-accelerated/build.cjs');
const {chat,decode}=require('./tokenizer.cjs')('models/qwen4-parts');
const MiB=2**20, GiB=2**30, mapping=40*216*1769472;
const assist=['off','wide','auto','on'],thresholds=[17,4,2,1];
const routes='docs/benchmark/inference-sets/records/0066-q8-hot/routes.tsv';
function planSession(batches,env=process.env,free=freemem()){
 assert(Array.isArray(batches)&&batches.length>0&&batches.length<=192,'Expected 1 to 192 batches');
 const width=batches[0].prompts?.length;
 assert([1,2,4,8,16].includes(width),'Expected 1, 2, 4, 8 or 16 independent requests');
 assert(['auto','216'].includes(env.AIOS_BATCH_HOST_SLOTS??'auto'),'Requires 216 mapped slots per layer');
 assert((env.AIOS_V2_Q4_AUDIT??'1')==='1','Route auditing cannot be disabled');
 assert(free>mapping+3*GiB,'Insufficient free RAM for mapped weights and 3 GiB reserve');
 const parts=Array.from(batches,({limit,prompts,policy})=>{
  assert(Array.isArray(prompts)&&prompts.length===width,'Batch width changed within session');
  const caps=Array.isArray(limit)?limit:Array(width).fill(limit);
  assert.equal(caps.length,width,'Expected one output limit per request');
  const p=assist.indexOf(policy??env.AIOS_V2_Q4_ASSIST??'auto');
  assert(p>=0,'Expected AIOS_V2_Q4_ASSIST=auto, off, on or wide');
  const requests=Array.from(prompts,(text,i)=>{
   assert(typeof text==='string'&&text.trim()&&text.length<=16384,'Missing or oversized request');
   const ids=chat(text),cap=caps[i];
   assert(Number.isInteger(cap)&&cap>=1&&ids.length+cap<=129,'Exceeds the 128-position context');
   return {cap,ids};
  });
  return {requests,p,floor:thresholds[p]};
 });
 const input=parts.map(({requests})=>requests.map(({cap,ids},i)=>[i,cap,0,ids.length,...ids].join(' ')+'\n').join('')).join('');
 const seed=width===16?24:width===8?40:44,legacy=width===8?96:64;
 const args=['output/qwen4-q4-v1',routes,'models/qwen4-parts',String(seed),String(legacy),String(width),'0','3',String(+(width>=8)),parts.map(x=>x.p).join('')];
 const helpers=parts.some(({floor})=>floor&&width>=floor)?13:0;
 const {dir}=layout();
 return {dir,exe:dir+'/aios-v2.exe',width,seed,legacy,input,parts,helpers,args};
}
function active(lengths){
 return Array.from({length:Math.max(...lengths)},(_,k)=>lengths.filter(n=>n>k).length);
}
const widthHelpers=(w,floor)=>w>=floor?13:0;
function verifyTrial(stdout,{width:w,seed,legacy,parts,helpers},trial,stageCount){
 const {p,floor,requests}=parts[trial];
 helpers=widthHelpers(w,floor);
 const lines=stdout.trim().split(/\r?\n/);
 const one=prefix=>{
  const a=lines.filter(s=>s.startsWith(prefix));
  assert.equal(a.length,1,'Missing or duplicate '+prefix);
  return a[0].slice(prefix.length);
 };
 for(const name of ['trial','after_reset','policy','precision','native','width','assist','resGraph','dispatchLists','int16_group','cacheFills','activeFloor'])one(name+'=');
 const adapter=one('adapter=').split(' dedicated_MiB=')[0];
 const m=Object.fromEntries([...stdout.matchAll(/\b([a-zA-Z_]\w*)=(\d+(?:\.\d+)?)(?=\s|$)/g)].map(a=>[a[1],Number(a[2])]));
 const check=fields=>{for(const [k,v] of Object.entries(fields))assert.equal(m[k],v,'Unexpected '+k+' in trial '+trial);};
 check({native:1,trial,width:w,policy:p,legacySlots:legacy,phases:1,helpers,ioDepth:8,protect:+(w>=8),context:128,
  precision:0,original:seed,int16_group:32,stages:stageCount,original_stages:38,shared:0,waveOps:1,waveMin:32,waveMax:32,
  fixed_count:40,host_slots:216,cold_per_layer:216,direct_bytes:mapping,fixedReads:1600,coldReads:8640,
  temporary:0,expert_mapping:1,expertPlaneReads:20480,reads:0,hits:0,copies:0,slotTransfers:0,grouped:1,
  groupLimit:16,gpuConstants:1,compactMode:3,constantBytes:6867776,writtenBytes:0,paired:1,groupedHead:1,
  resGraph:1,layersPerList:40,audited:1,sparse:1,resubmit:1,deferDown:1,clocked:0,base_calls:0,
  assist:p?3:0,activeFloor:floor,sideWords:0,sideMatch:0,preWords:0,preMatch:0});
 assert(adapter&&m.dedicated_MiB>0&&m.hot===m.expanded&&m.hot===m.page_count+40&&m.page_count>0&&m.page_count<=64);
 assert(m.graphRequired<=m.graphBudget&&m.graphBudget===m.budget&&m.after_reset+384*MiB<=m.reset_budget&&
  m.local_after+384*MiB<=m.local_budget&&m.nonlocal_after+512*MiB<=m.host_budget&&m.free_min>=3*GiB,'Low memory margin');
 assert(m.bootMs>=m.direct_ms&&m.direct_ms>0&&m.setup_ms>=0&&m.decode_cpu_ms>=0&&m.first_ms>0&&m.decode_ms>=0);
 for(const word of ['done','lane','request'])assert.equal(lines.filter(s=>s.startsWith(word+'=')).length,w);
 const end=x=>x===248044||x===248046;
 let digest=14695981039346656037n;
 const times=[],outputs=requests.map(({ids,cap},j)=>{
  const tokens=JSON.parse(one('done='+j+' tokens=')),ready=JSON.parse(one('lane='+j+' ready_ms='));
  assert(Array.isArray(tokens)&&tokens.length>0&&tokens.length<=cap&&tokens.every(x=>Number.isInteger(x)&&x>=0&&x<248320));
  const eos=end(tokens.at(-1));
  assert((eos||tokens.length===cap)&&!tokens.slice(0,-1).some(end),'Invalid stop');
  assert(Array.isArray(ready)&&ready.length===tokens.length&&ready.every((x,k)=>Number.isFinite(x)&&x>=0&&(!k||x>ready[k-1])));
  assert(ready[0]<=m.first_ms+.01);
  times.push(ready);
  const audit=one('request='+j+' routeHash=').match(/^([0-9a-f]{16}) visits=(\d+)$/);
  assert(audit&&+audit[2]===320*(ids.length+tokens.length-1),'Incomplete expert visits');
  digest=BigInt.asUintN(64,(digest^BigInt('0x'+audit[1]))*1099511628211n);
  return {ids:tokens,text:decode(tokens),stop:eos?'eos':'limit',routeHash:audit[1]};
 });
 const routeHash=digest.toString(16).padStart(16,'0');
 assert(one('resGraph=').endsWith(' digest='+routeHash),'Invalid route digest');
 const calls=one('dispatch=').split(',').map(Number);
 assert(calls.length===38&&calls.every(k=>Number.isSafeInteger(k)&&k>=0)&&
  [0,2,4,6,14,15,17,22,23,24,25,27,28,29,32,33,34,36,37].every(k=>calls[k]>0));
 const pl=active(requests.map(q=>q.ids.length)),dl=active(times.map(t=>t.length-1));
 const sum=a=>a.reduce((n,x)=>n+x,0);
 const groups=dl.length,steps=sum(dl),multi=dl.filter(n=>n>1),joint=multi.length,items=sum(multi);
 let boundary=m.first_ms;
 for(let k=1;k<=groups;k++){
  const values=times.filter(a=>a.length>k).map(a=>a[k]);
  assert(values.every(v=>v>boundary),'Unexpected overlap between steps');
  boundary=Math.max(...values);
 }
 assert(Math.abs(m.decode_ms-(boundary-m.first_ms))<=Math.max(1,m.decode_ms*.001),'Decode timeline mismatch');
 const layers=40*dl.filter(n=>floor&&n>=floor).length,projected=40*(steps+sum(pl));
 check({steps,graphSteps:steps,q4_router:projected,q4_output:projected,retainedBytes:projected/40*m.constantBytes,
  parallel_input:w===1?projected:0,wideGroups:dl.filter(n=>n>8).length,graphLists:groups,graphBatches:groups,
  rankCalls:40*groups,cacheDispatch:40*groups,downFills:40*groups,headGroups:joint,headItems:items,
  sideLayers:layers,assistLists:2*layers,dispatchLists:groups+steps-items+joint+2*layers,
  pairedGate:calls[36],pairedDown:calls[37],selectCount:calls[2],mixLaunch:calls[10],wide_calls:calls[10],
  gateLaunch:calls[36],downLaunch:calls[37],tileNorms:calls[7]+calls[27],inputDual:calls[12]+calls[35],
  outputDual:calls[33],routerPair:calls[32]});
 assert(calls[28]===groups+1&&calls[29]===groups+1&&m.recorded+m.reissued===groups);
 assert(m.sideReads===m.sideJobs&&m.sideMax<=128&&m.sideBusy<=layers&&m.sideJobs<=m.requests&&m.sideCompute>=0&&m.sideWait>=0);
 if(!layers)assert.equal(m.sideJobs,0);
 if(!floor||floor>w)assert.equal(m.preAssist,0);
 const count=m.cacheFills+m.cacheHits+m.cacheBypass;
 assert(count>=0&&count<=m.requests&&m.requests<=steps*320);
 const tps=steps?1000*steps/m.decode_ms:0;
 assert(Number.isFinite(tps)&&Math.abs(tps-m.tps)<=.000051+(steps?tps*.000501/m.decode_ms:0),'Invalid throughput');
 checkStages(m,calls,pl,dl,check);
 return {engine:'AIOS GPU-First V2',mode:'accelerated',width:w,policy:assist[p],adapter,weights:'Q4',activation:'INT16',group:32,
  hostSlots:216,fixed:40,pool:m.page_count,expertsPerLayer:m.hot,audit:true,routeHash,
  helpers:{threads:helpers,floor:p?floor:null,decodeJobs:m.sideJobs,decodeLayers:layers,promptJobs:m.preAssist,wallMs:m.sideCompute},
  cache:{fills:m.cacheFills,hits:m.cacheHits,bypass:m.cacheBypass},steps,wideGroups:m.wideGroups,headGroups:joint,
  bootMs:m.bootMs,setupMs:m.setup_ms,firstMs:m.first_ms,decodeMs:m.decode_ms,totalTokensPerSecond:tps,
  completionMs:m.setup_ms+m.first_ms+m.decode_ms,firstByLaneMs:times.map(t=>t[0]),lastByLaneMs:times.map(t=>t.at(-1)),
  decodeCpuMs:m.decode_cpu_ms,workingSetPeakMiB:m.peak_MiB,gpuAllocatedMiB:m.local_after/MiB,
  hostAllocatedMiB:m.nonlocal_after/MiB,minimumFreeMiB:m.free_min/MiB,outputs};
}
function checkStages(m,calls,pl,dl,check){
 assert.equal(m.stages,107);
 const pairs=m.width<=2?80*(pl.length+dl.length):0;
 check({expertSwitch:3,deltaMode:2,laneMode:3,pipeMode:m.width===16?2:1,tileMode:m.width<=2?3:2,
  earlyCalls:m.cacheDispatch,lateCalls:m.cacheDispatch,vocabMode:3,wordJobs:calls[28],topJobs:calls[29],
  tileDowns:pairs,tilePacks:pairs});
}
function verifySession(stdout,plan,stageCount){
 const [header,...trials]=stdout.replaceAll('\r','').split(/^after_reset=/m);
 assert.equal(trials.length,plan.parts.length,'Missing or extra trial');
 return trials.map((raw,i)=>verifyTrial(header+'after_reset='+raw,plan,i,stageCount));
}
function askSession(batches,env=process.env){
 const plan=planSession(batches,env);
 const {program,kernels}=inspect(plan.dir);
 const started=performance.now();
 const child=spawnSync(plan.exe,plan.args,{input:plan.input,env:{...process.env,AIOS_PHASES:'1'},
  encoding:'utf8',windowsHide:true,maxBuffer:32*MiB});
 const processMs=performance.now()-started;
 if(child.error)throw child.error;
 if(child.status!==0)throw Error(child.stderr||child.stdout||'Native GPU process failed');
 return {build:plan.dir,programHash:program,processMs,batches:verifySession(child.stdout,plan,kernels.length)};
}
function askAccelerated(limit,prompts,env=process.env){
 const {batches,...meta}=askSession([{limit,prompts}],env);
 return {...batches[0],...meta};
}
module.exports={planSession,verifySession,askSession,askAccelerated};
if(require.main===module){
 try{console.log(JSON.stringify(askAccelerated(Number(process.argv[2]),process.argv.slice(3)),null,2));}
 catch(error){console.error(error.message);process.exitCode=1;}
}
