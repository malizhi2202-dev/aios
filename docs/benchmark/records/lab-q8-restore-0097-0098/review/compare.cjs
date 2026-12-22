// node .../review/compare.cjs   (read only, output JSON on stdout)
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const history=path.resolve(__dirname,'../../../inference-sets/records');
const start=(lines,k)=>lines.filter(l=>l.startsWith(k+'='));
const sum=(lines,k)=>lines.reduce((n,l)=>{
  const m=l.match(new RegExp('(?:^| )'+k+'=([\\d.]+)(?: |$)'));
  assert(m,'missing '+k+' on '+l.slice(0,100));
  return n+Number(m[1]);
},0);
const round=n=>+n.toFixed(4);
const fields={
  dx12_device:null,dx12_expert_layers:null,dx12_mode:['init_ms'],hot_k:['upload_ms'],waves:['load_ms'],
  schedule:null,kv_direct:null,request:null,done:['ttft','total'],
  wave:['first','last','wait_ms','moe_ms','draft_ms'],reuse_wave:null,state_swap:null,shared_cpu:['joint_ms'],
  phase:['pre_wait','pre_hot','pre_moe','pre_head','pre_draft','gen_wait','gen_hot','gen_moe','gen_head','gen_draft'],
  core:['ple','mix_att','mix_ffn','lin_in','lin_out','prep','state','save','full_in','full_out','kv','rollback','head_dx'],
  overlap:['hidden','span_ns','tail_ns'],hit_pair:['small_ms'],
  moe:['dense_ms','hit_ms','cold_ms','single_ms','read_ms'],mtp_batch:null,dense_calls:['dense_wait_ms'],
  dx12_calls:null,q8_chain:null,hot_dispatches:['hot_busy_ms'],hot_batches:['hot_wait_ms'],
  cold_jobs:['cold_join_ms','cold_compute_ms']
};
function signature(rows,key){
  return start(rows,key).map(l=>{
    if(key==='wave')l=l.replace(/\(\d+(\.\d+)?(?:e[+-]?\d+)?, /g,'(');
    return l.split(' ').filter(s=>!fields[key]?.includes(s.split('=')[0])).join(' ');
  });
}
function diff(ref,src){
  const delta={};
  for(const key in fields){
    const a=signature(ref,key),b=signature(src,key);
    const ids=Array.from({length:Math.max(a.length,b.length)},(_,i)=>i).filter(i=>a[i]!==b[i]);
    if(ids.length){
      const i=ids[0],left=a[i]?.split(' ')||[],right=b[i]?.split(' ')||[];
      delta[key]={rows:ids.length,first:i,old:left.filter((s,j)=>s!==right[j]).slice(0,5),
        new:right.filter((s,j)=>s!==left[j]).slice(0,5)};
    }
  }
  return delta;
}
function metrics(lines){
  const get=(k,stage)=>start(lines,k).filter(l=>!stage||l.includes(' stage='+stage+' '));
  const waves=get('wave'), phase=get('phase'),gen=get('core','gen'),moe=get('moe','gen');
  const count=sum(waves,'decoded'), sec=sum(waves,'last')-sum(waves,'first');
  const runs=get('waves').length;
  assert(count>0&&sec>0&&runs>0);
  const first=waves.map(l=>sum([l],'first')).sort((a,b)=>a-b);
  const peaks=get('peak_bytes');
  const per=(rows,keys,units=1)=>Object.fromEntries(keys.map(k=>[k,round(sum(rows,k)/count/units)]));
  return {requests:get('done').length/runs,cap:sum(get('waves'),'cap')/runs,k:sum(get('hot_k'),'hot_k')/runs,
    batches:waves.length/runs,lanes:[...new Set(waves.map(l=>sum([l],'lanes')))],
    firstP95Seconds:round(first[Math.ceil(.95*first.length)-1]),
    includingFirst:round((count+get('done').length)/sum(waves,'last')),
    peakMiB:peaks.length?round(Math.max(...peaks.map(l=>sum([l],'peak_bytes')))/1048576):null,
    availableMiB:get('requested_slots').map(l=>sum([l],'available_mib')),
    startupBudget:get('requested_slots').map(l=>sum([l],'slot_budget')),
    tokens:count/runs,rate:round(count/sec),msPerToken:round(sec*1000/count),
    accepted:sum(waves,'accepted')/runs,attempted:sum(waves,'attempted')/runs,
    misses:phase.length?sum(phase,'gen_miss')/runs:null,fused:phase.length?sum(phase,'gen_fuse')/runs:null,
    groups:moe.length?sum(get('overlap','gen'),'groups')/runs:null,hidden:moe.length?sum(get('overlap','gen'),'hidden')/runs:null,
    saves:sum(get('state_swap'),'saves')/runs,shared:sum(get('shared_cpu'),'batches')/runs,
    coldJobs:sum(get('cold_jobs'),'cold_jobs')/runs,
    phaseMs:phase.length?per(phase,['gen_wait','gen_hot','gen_moe','gen_head','gen_draft']):null,
    coreMs:gen.length?per(gen,fields.core,1e6):null,moeMs:moe.length?per(moe,fields.moe):null};
}
function telemetry(base){
  const path=base+'.csv';
  if(!fs.existsSync(path))return null;
  const samples=read(path).map(l=>l.split(',').slice(1).map(Number))
    .filter(([u,m,p,t])=>m>6200&&u>=0&&u<=100&&p>0&&p<150&&t>0&&t<110);
  return samples.length?{n:samples.length,avgGpuPercentMiBWattC:[0,1,2,3].map(i=>round(samples.reduce((n,row)=>n+row[i],0)/samples.length))}:null;
}
function checked(base) {
  const lines=read(base+'.txt');
  assert.equal(JSON.parse(lines.at(-1)).status,0,base);
  return lines;
}
const report={};
for(const ver of ['97','98'])for(const w of [1,2,4,8]){
  const key=(ver==='97'?'cpu':'mix')+w;
  const old=path.join(history,ver==='97'?'0097-q8-mtp':'0098-q8-layout',key);
  const first=checked(old+'_1'),second=checked(old+'_2');
  const row=report[key]={historic:metrics(first.concat(second)),secondRunDiff:diff(first,second),
    gpu:[telemetry(old+'_1'),telemetry(old+'_2')]};
  function compare(name,base,original=false){
    const lines=original?read(base+'.txt'):checked(base);
    row[name]={metrics:metrics(lines),differences:diff(first,lines),gpu:telemetry(base)};
  }
  compare('restore',path.join(__dirname,'..',key+(key==='cpu1'?'_3':'_1')));
  if(key==='cpu1')compare('lowerCap',path.join(__dirname,'..','cpu1_2'));
  if(key==='mix8'){
    compare('before',path.join(__dirname,'before8'),true);
    compare('after',path.join(__dirname,'after8'));
  }
  const replay=path.join(__dirname,'replay'+ver+(w===8?'':'w'+w));
  if(!process.argv.includes('--previous-only')||w===8)compare('replay',replay);
  assert.deepEqual(row.secondRunDiff,{},key+' original runs differ');
  for(const [name,item] of Object.entries(row)){
    if(!item?.metrics)continue;
    const {metrics:m,differences:d}=item;
    assert(!d.request&&!d.done,key+' '+name+' request or output mismatch');
    if(name==='before'){
      assert.deepEqual(m.lanes,[1]);
      assert.equal(m.batches,32);
      assert(d.schedule);
      continue;
    }
    if(m.cap===row.historic.cap)assert.deepEqual(d,{},key+' '+name);
    else{
      assert.equal(ver,'97');
      assert.equal(m.cap,104);
      assert.deepEqual(Object.keys(d).filter(k=>!['waves','wave','phase','overlap','hit_pair','moe'].includes(k)),[]);
      assert.equal(m.attempted,row.historic.attempted);
      assert.equal(m.accepted,row.historic.accepted);
      assert.equal(m.tokens,row.historic.tokens);
    }
  }
}
console.log(JSON.stringify(report,null,2));
