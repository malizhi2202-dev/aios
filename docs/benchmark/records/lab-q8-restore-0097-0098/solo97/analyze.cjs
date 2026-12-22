'use strict';
// Reads only the stored runs, plus the corresponding original 0097 and restored sources.
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path');
const dir=__dirname+'/',old=dir+'../../../inference-sets/records/0097-q8-mtp/';
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const round=x=>+x.toFixed(5);
const rows=(ls,k)=>ls.filter(l=>l.startsWith(k+'='));
const field=(l,k)=>{
  const m=l.match(new RegExp('(?:^| )'+k+'=([\\d.]+)( |$)'));
  assert(m,k+' '+l.slice(0,70));return +m[1];
};
const sum=(ls,k)=>ls.reduce((n,l)=>n+field(l,k),0);
const pct=(a,b)=>round((a/b-1)*100);
const getPct=(xs,p)=>xs.slice().sort((a,b)=>a-b)[Math.ceil(xs.length*p)-1];
const sig=(ls,k)=>rows(ls,k).map(l=>l.replace(/ ttft=.* tokens=/,' '));
function costs(lines,filter=()=>true){
  const sel=k=>rows(lines,k).filter(l=>filter(field(l,k)));
  const wave=sel('wave'),phase=sel('phase'),gen=k=>sel(k).filter(l=>l.includes(' stage=gen '));
  const core=gen('core'),moe=gen('moe'),overlap=gen('overlap');
  const n=sum(wave,'decoded'),lanes=sum(wave,'lanes'),first=sum(wave,'first'),last=sum(wave,'last');
  const time=last-first;
  for(const ls of [phase,moe,overlap,core])assert.equal(ls.length,wave.length);
  assert(n>0&&time>0);
  const phaseMs=k=>round(sum(phase,'gen_'+k)/n);
  const coreMs=(...ks)=>round(ks.reduce((s,k)=>s+sum(core,k),0)/1e6/n);
  const hits=sum(moe,'hits'),miss=sum(phase,'gen_miss');
  const accepted=sum(wave,'accepted'),attempted=sum(wave,'attempted');
  const batches=wave.map(l=>field(l,'first'));
  const steps=wave.flatMap(l=>JSON.parse(l.split(' times=')[1].replaceAll('(','[').replaceAll(')',']')).slice(1).map(t=>t[0]));
  return {requests:lanes,waves:wave.length,decoded:n,decodeSeconds:round(time),rate:round(n/time),msPerToken:round(time*1e3/n),
    includingFirst:round((n+lanes)/last),firstWaveSeconds:batches[0],firstP50:round(getPct(batches,.5)),firstP95:round(getPct(batches,.95)),
    stepP95Ms:round(getPct(steps,.95)),stepP99Ms:round(getPct(steps,.99)),
    attempted,accepted,acceptPct:round(100*accepted/attempted),hits,miss,cpuHitPct:round(100*hits/(hits+miss)),
    coldFused:sum(phase,'gen_fuse'),moeMs:phaseMs('moe'),waitMs:phaseMs('wait'),hotWaitMs:phaseMs('hot'),
    nonFusedReadTailMs:sum(overlap,'groups')?round(sum(overlap,'tail_ns')/n/1e6):null,
    headMs:phaseMs('head'),draftMs:phaseMs('draft'),pleMs:coreMs('ple'),branchMixMs:coreMs('mix_att','mix_ffn'),
    attentionMs:coreMs('lin_in','lin_out','full_in','full_out'),stateMs:coreMs('state','save')};
}
function summarize(raw,tag){
  const csv=dir+tag+'.csv';
  const readings=fs.existsSync(csv)?read(csv).map(l=>l.split(',').slice(1).map(Number)).filter(([u,m,p,t])=>m>6200&&u>=0&&u<=100&&p>0&&p<150&&t>0&&t<110):[];
  const done=rows(raw,'done');
  const stats=costs(raw);
  const hints=rows(raw,'requested_slots')[0],mode=rows(raw,'waves')[0];
  const cap=field(mode,'cap'),budget=field(hints,'slot_budget');
  assert.equal(cap,Math.min(Math.floor(budget/4)*4,108));
  assert.equal(field(rows(raw,'hot_k')[0],'hot_k'),39);
  assert.equal(stats.decoded+stats.requests,sum(done,'output'));
  const time=rows(raw,'peak_bytes'),mtp=rows(raw,'mtp_batch')[0];
  return {tag,availableMiB:field(hints,'available_mib'),slotBudget:budget,cap,hotK:39,
    schedule:rows(raw,'schedule').map(l=>[field(l,'lanes'),field(l,'threads'),l.match(/ cold=(\w+)/)[1]]),
    mtpBatches:field(mtp,'mtp_batch'),kvOnly:field(mtp,'kv_only'),
    peakMiB:round(Math.max(...time.map(l=>field(l,'peak_bytes')))/1048576),
    gpuSamples:readings.length,peakCardMiB:readings.length?Math.max(...readings.map(r=>r[1])):null,
    cardUtilPct:readings.length?round(readings.reduce((s,r)=>s+r[0],0)/readings.length):null,
    inputRange:[Math.min(...done.map(l=>field(l,'input'))),Math.max(...done.map(l=>field(l,'input')))],
    outputRange:[Math.min(...done.map(l=>field(l,'output'))),Math.max(...done.map(l=>field(l,'output')))],
    ...stats};
}
const partial=process.argv.includes('--partial');
const complete=tag=>fs.existsSync(dir+tag+'.txt')&&read(dir+tag+'.txt').at(-1).includes('"status":0');
const report={auto:{},guard:{},newSet:{}};
for(const w of [1,2,4,8]){
  const tag='auto'+w+'_1';
  if(partial&&!complete(tag))continue;
  const orig=read(old+'cpu'+w+'_1.txt'),second=read(old+'cpu'+w+'_2.txt');
  const hist=orig.concat(second);
  const rebuilt=read(dir+'../cpu'+w+(w===1?'_3':'_1')+'.txt');
  const raw=read(dir+tag+'.txt');
  for(const k of ['request','done','schedule','mtp_batch','dx12_calls'])assert.deepEqual(sig(raw,k),sig(orig,k),tag+' '+k);
  const prior=costs(hist),result=summarize(raw,tag);
  const base=round(prior.rate),best=w===8?28.98:base;
  const value=report.auto[w]={prior,current:result,lastRecovery:costs(rebuilt),
    delta97Pct:pct(result.rate,base),deltaBestPct:pct(result.rate,best)};
  if(w===1){
    value.short={prior:costs(hist,i=>i<32),current:costs(raw,i=>i<32)};
    value.long={prior:costs(hist,i=>i>=32),current:costs(raw,i=>i>=32)};
  }
}
for(const w of [4,2,1]){
  const tag='direct'+w;
  if(partial&&!complete(tag))continue;
  const raw=read(dir+tag+'.txt');
  const orig=read(old+'cpu'+w+'_1.txt'),head=JSON.parse(raw[0]),ref=JSON.parse(orig[0]);
  const same=JSON.parse(read(dir+'auto'+w+'_1.txt')[0]);
  assert.equal(head.exe.toLowerCase(),same.hashes['output/aios-lab/release/aios-lab.exe']);
  assert.equal(head.dll.toLowerCase(),same.hashes['output/aios-lab/release/aios_dx12.dll']);
  assert.deepEqual(head.args,ref.args);
  assert.deepEqual(head.opts,{...same.opts,...(w===1?{AIOS_LAB_PLE_STATS:'1'}:{})});
  for(const k of ['request','done','schedule','mtp_batch','dx12_calls'])assert.deepEqual(sig(raw,k),sig(orig,k),tag+' '+k);
  const result=report.auto[w].direct=summarize(raw,tag);
  assert.equal(result.attempted,report.auto[w].current.attempted);
  assert.equal(result.accepted,report.auto[w].current.accepted);
  result.delta97Pct=pct(result.rate,report.auto[w].prior.rate);
  if(w===1){
    const details=rows(raw,'ple_split').filter(l=>l.includes(' stage=gen '));
    assert.equal(details.length,34);
    result.short=costs(raw,i=>i<32);
    result.long=costs(raw,i=>i>=32);
    const cost=k=>round(sum(details,k)/1e6/result.decoded);
    result.ple={reads:sum(details,'reads'),mapped:sum(details,'mapped'),slow:sum(details,'slow'),
      maxMs:round(Math.max(...details.map(l=>field(l,'max_ns')))/1e6),
      lookup:cost('lookup_ns'),accessWithinLookup:cost('access_ns'),slowWithinAccess:cost('slow_ns'),
      key:cost('key_ns'),value:cost('value_ns'),post:cost('post_ns')};
  }
}
for(const tag of ['guard1_1','check1_1']){
  if(partial&&!complete(tag))continue;
  const raw=read(dir+tag+'.txt'),orig=read(old+tag+'.txt');
  for(const k of ['request','done','mtp_batch','shared_slot','dx12_calls'])assert.deepEqual(sig(raw,k),sig(orig,k));
  const check=tag==='check1_1';
  const hot=field(rows(raw,'hot_dispatches')[0],'hot_checked');
  const other=field(rows(raw,'dx12_calls')[0],'checked');
  assert.equal(hot,check?103836672:0);assert.equal(other,check?70228480:0);
  report.guard[tag]={requests:rows(raw,'done').length,mtp:rows(raw,'mtp_batch')[0],shared:rows(raw,'shared_slot')[0],hot,other};
}
for(const tag of ['fresh1_1','mixed8_1']){
  if(partial&&!complete(tag))continue;
  const raw=read(dir+tag+'.txt');
  const res=report.newSet[tag]=summarize(raw,tag);
  if(tag.startsWith('mixed')){
    const single=read(dir+'fresh1_1.txt');
    for(const k of ['request','done'])assert.deepEqual(sig(raw,k),sig(single,k));
    res.perWave=rows(raw,'wave').map((l,i)=>costs(raw,j=>j===i));
  }
}
console.log(JSON.stringify(report,null,2));
