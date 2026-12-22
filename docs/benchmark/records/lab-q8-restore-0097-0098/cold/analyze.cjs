'use strict';
// Read-only report. No model process is launched.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const dir=__dirname+'/';
const hist=dir+'../../../inference-sets/records/0098-q8-layout/';
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const round=x=>+x.toFixed(5);
const sum=(rows,k)=>rows.reduce((a,r)=>{
  assert(Number.isFinite(+r[k]),'missing '+k);return a+Number(r[k]);
},0);
const avg=(arr,k)=>round(sum(arr,k)/arr.length);
const percentile=(arr,q)=>arr.slice().sort((a,b)=>a-b)[Math.ceil(arr.length*q)-1];
const phaseNames=['pre','gen'];
const host=read(dir+'host.csv');
const names=host.shift().split(',');
const samples=host.map(line=>{
  const cols=line.split(',');
  assert.equal(cols.length,names.length);
  return Object.fromEntries(names.map((k,i)=>[k,Number(cols[i])]));
});
function resource(base,t0,t1) {
  const sub=samples.filter(r=>r.time_ms>=t0&&r.time_ms<=t1);
  const gpu=read(base+'.csv').map(l=>l.split(',').slice(1).map(Number))
    .filter(([u,m,p,t])=>m>6200&&u>=0&&u<=100&&p>0&&p<150&&t>0&&t<110);
  assert(sub.length>0&&gpu.length>0,base);
  return {hostSamples:sub.length,gpuSamples:gpu.length,
    readMiBps:round(avg(sub,'read_Bps')/1048576),writeMiBps:round(avg(sub,'write_Bps')/1048576),
    readOps:avg(sub,'read_ops'),avgReadQueue:avg(sub,'avg_read_queue'),maxQueue:Math.max(...sub.map(x=>x.queue_now)),
    minAvailableMiB:Math.min(...sub.map(x=>x.available_MiB)),cpuPerfPct:avg(sub,'cpu_perf_pct'),
    cpuMHzCounter:avg(sub,'cpu_MHz'),cpuLoadPct:avg(sub,'cpu_load_pct'),
    gpuLoadPct:round(gpu.reduce((s,r)=>s+r[0],0)/gpu.length),peakGpuMiB:Math.max(...gpu.map(r=>r[1])),
    watts:round(gpu.reduce((s,r)=>s+r[2],0)/gpu.length)};
}
const select=(lines,k)=>lines.filter(l=>l.startsWith(k+'='));
function parse(lines,k) {
  return select(lines,k).map(l=>Object.fromEntries(l.split(' ').map(t=>t.split('='))));
}
function verify(lines,ref,width){
  assert.equal(JSON.parse(lines.at(-1)).status,0);
  const norm=(ls,k)=>select(ls,k).map(l=>{
    if(k==='done')return l.replace(/ ttft=.* tokens=/,' ');
    if(k==='wave')return l.split(' times=')[0].replace(/ (first|last|wait_ms|moe_ms|draft_ms)=[^ ]+/g,'');
    return l.replace(/ (joint_ms|init_ms|upload_ms|load_ms|dense_wait_ms|hot_busy_ms|hot_wait_ms|cold_join_ms|cold_compute_ms)=[^ ]+/g,'');
  });
  for(const k of ['request','done','schedule','wave','reuse_wave','mtp_batch','state_swap','shared_cpu','dx12_calls',
                   'dense_calls','cold_jobs','hot_k','waves','dx12_mode','hot_dispatches','hot_batches','kv_direct','q8_chain']){
    assert.deepEqual(norm(lines,k),norm(ref,k),k);
  }
  const phases=parse(lines,'phase'),old=parse(ref,'phase');
  const n=width===1?34:32;
  assert.equal(select(lines,'done').length,n);
  assert.equal(phases.length,n/width);
  for(const k of ['pre_miss','pre_fuse','gen_miss','gen_fuse'])
    assert.deepEqual(phases.map(r=>r[k]),old.map(r=>r[k]),k);
}
const breakdown=['launch_ns','read_ns','handoff_ns','compute_ns','collect_ns'];
function traceMetrics(data,n){
  const total=sum(data,'total_ns');
  const groups=sum(data,'groups');
  const perToken=(k)=>round(sum(data,k)/1e6/n);
  const millis=Object.fromEntries(breakdown.map(k=>[k.slice(0,-3),perToken(k)]));
  return {groups,jobs:sum(data,'jobs'),hidden:sum(data,'hidden'),fused:sum(data,'fused'),
    gateLast:sum(data,'gate'),gateLastPct:round(100*sum(data,'gate')/groups),
    waitMsPerToken:perToken('total_ns'),msPerToken:millis,readPct:round(100*sum(data,'read_ns')/total),
    waitOver1msPct:round(100*sum(data,'over_1ms_ns')/total),
    meanCriticalReadMs:round(sum(data,'critical_read_ns')/groups/1e6),
    criticalStartMs:round(sum(data,'issue_to_begin_ns')/groups/1e6),
    issuedToReadyMs:round(sum(data,'issue_to_ready_ns')/groups/1e6),
    largestWaitMs:round(Math.max(...data.map(r=>Number(r.max_ns)))/1e6)};
}
function metrics(lines,w,traceExpected=false){
  const waves=parse(lines,'wave'),ph=parse(lines,'phase'),moe=parse(lines,'moe').filter(r=>r.stage==='gen');
  const over=parse(lines,'overlap').filter(r=>r.stage==='gen');
  const core=parse(lines,'core').filter(r=>r.stage==='gen');
  for(const rows of [ph,over,core,moe])assert.equal(rows.length,waves.length);
  const tokens=sum(waves,'decoded'),seconds=sum(waves,'last')-sum(waves,'first');
  const runs=select(lines,'waves').length,requests=select(lines,'done').length;
  const rate=tokens/seconds;
  const base={1:18.92,2:23.05,4:26.78,8:27.88}[w],best=w===8?28.98:base;
  const ms=(items,key)=>round(sum(items,key)/tokens);
  const calc=(...keys)=>round(keys.reduce((n,k)=>n+sum(core,k),0)/1e6/tokens);
  const parsed=parse(lines,'cold_trace');
  assert.equal(parsed.length,traceExpected?waves.length*2:0);
  const result={runs,tokens:tokens/runs,requests:requests/runs,rate:round(rate),
    delta97Pct:round(100*(rate/base-1)),deltaBestPct:round(100*(rate/best-1)),
    includingFirst:round((tokens+requests)/sum(waves,'last')),msPerToken:round(1000/rate),
    firstP95:round(percentile(waves.map(r=>Number(r.first)),.95)),
    peakMiB:round(Math.max(...parse(lines,'peak_bytes').map(r=>+r.peak_bytes))/1048576),
    attempted:sum(waves,'attempted')/runs,accepted:sum(waves,'accepted')/runs,
    misses:sum(ph,'gen_miss')/runs,coldMiBPerToken:round(3.1875*sum(ph,'gen_miss')/tokens),
    genWait:ms(ph,'gen_wait'),genMoE:ms(ph,'gen_moe'),genHot:ms(ph,'gen_hot'),genHead:ms(ph,'gen_head'),
    genDraft:ms(ph,'gen_draft'),hitMs:ms(moe,'hit_ms'),coldCpuMs:ms(moe,'cold_ms'),
    mixMs:calc('mix_att','mix_ffn'),inputMs:calc('lin_in','full_in'),outputMs:calc('lin_out','full_out'),
    stateMs:calc('state','save'),preparationMs:calc('ple','prep','kv','rollback'),
    fusedWorkerSum:ms(parse(lines,'cold_jobs'),'cold_compute_ms'),
    groups:sum(over,'groups')/runs,hidden:sum(over,'hidden')/runs,
    readTailMs:w===8?null:round(sum(over,'tail_ns')/tokens/1e6),
    readSpanMs:w===8?null:round(sum(over,'span_ns')/tokens/1e6),
    readWorkerSum:w===8?null:ms(moe,'read_ms')};
  if(!traceExpected)return result;
  for(const [i,stage] of phaseNames.entries()){
    const data=parsed.filter(r=>+r.stage===i),ov=parse(lines,'overlap').filter(r=>r.stage===stage);
    assert.equal(data.length,ph.length);
    data.forEach((row,j)=>{
      const fused=i===1&&w===8;
      assert.equal(row.cold_trace,ph[j].phase);
      assert.equal(row.jobs,ph[j][stage+'_miss']);
      assert.equal(+row.fused,fused?+row.groups:0);
      const total=+row.total_ns;
      assert.equal(total,breakdown.reduce((s,k)=>s+Number(row[k]),0));
      assert(Math.abs(total/1e6-Number(ph[j][stage+'_wait']))<0.00002,'wait difference '+stage+' '+j);
      if(!fused){
        assert.equal(row.groups,ov[j].groups);
        assert.equal(row.hidden,ov[j].hidden);
        assert.equal(row.issue_to_ready_ns,ov[j].span_ns);
        assert.equal(+row.launch_ns+Number(row.read_ns),+ov[j].tail_ns);
        assert.equal(+row.compute_ns+Number(row.handoff_ns),0);
      }
    });
    if(i===1)result.trace=traceMetrics(data,tokens);
  }
  return result;
}
const order='control4_1 trace4_1 trace8_1 control8_1 trace8_2 trace4_2 trace1_1 trace2_1'.split(' ');
const report={order,hashes:{},runs:{},groups:{},historyGap:{}};
const partial=process.argv.includes('--partial');
const selected=order.filter(tag=>{
  if(!partial)return true;
  return fs.existsSync(dir+tag+'.txt')&&read(dir+tag+'.txt').at(-1).includes('"status":0');
});
for(const w of [1,2,4,8]){
  const first=read(hist+'mix'+w+'_1.txt'),second=read(hist+'mix'+w+'_2.txt');
  const prev=read(dir+'../mix'+w+'_1.txt'),review=read(dir+'../review/replay98'+(w===8?'':'w'+w)+'.txt');
  [first,second,prev,review].forEach(r=>verify(r,first,w));
  const g=report.groups[w]={historical:metrics(first.concat(second),w),restore:metrics(prev,w),review:metrics(review,w)};
  const ref=JSON.parse(first[0]);
  const traced=[];
  for(const tag of selected.filter(t=>t.includes(w+'_'))){
    const file=dir+tag,raw=read(file+'.txt'),head=JSON.parse(raw[0]),foot=JSON.parse(raw.at(-1));
    const isTrace=tag.startsWith('trace');
    assert.equal(head.name,tag);assert.equal(foot.name,tag);
    assert.deepEqual(head.args,ref.args);
    assert.deepEqual({...head.opts,AIOS_QWEN4_EXE:ref.opts.AIOS_QWEN4_EXE},ref.opts);
    const folder=isTrace?'output/aios-lab-q8-cold-audit/':'output/aios-lab-recovered/0098/';
    assert.equal(head.opts.AIOS_QWEN4_EXE,folder+ref.opts.AIOS_QWEN4_EXE);
    for(const [f,h] of Object.entries(ref.hashes)){
      if(f.startsWith('output/aios-lab/')){
        const local=folder+f;
        report.hashes[local]??=createHash('sha256').update(fs.readFileSync(local)).digest('hex');
        assert.equal(head.hashes[f],report.hashes[local]);
      }else assert.equal(head.hashes[f],h);
    }
    verify(raw,first,w);
    const row=metrics(raw,w,isTrace);
    row.seconds=round((foot.end-head.start)/1000);
    row.resources=resource(file,head.start,foot.end);
    report.runs[tag]=row;
    if(isTrace)traced.push(...raw);
    else g.control=row;
  }
  if(traced.length)g.trace=metrics(traced,w,true);
  for(const version of [97,98]){
    const key=(version===97?'cpu':'mix')+w;
    const base=dir+'../../../inference-sets/records/'+(version===97?'0097-q8-mtp/':'0098-q8-layout/');
    const a=read(base+key+'_1.txt'),b=read(base+key+'_2.txt');
    const rebuilt=read(dir+'../'+key+(key==='cpu1'?'_3':'_1')+'.txt');
    verify(b,a,w);verify(rebuilt,a,w);
    const previous=metrics(a.concat(b),w),now=metrics(rebuilt,w);
    const delta=k=>round(now[k]-previous[k]);
    report.historyGap[key]={
      cap:+parse(rebuilt,'waves')[0].cap,misses:now.misses,historicalRate:previous.rate,rebuiltRate:now.rate,
      originalWait:previous.genWait,rebuiltWait:now.genWait,
      originalTail:previous.readTailMs,rebuiltTail:now.readTailMs,
      totalDeltaMs:delta('msPerToken'),waitDeltaMs:delta('genWait'),
      readTailDeltaMs:w===8?null:delta('readTailMs'),otherDeltaMs:round(delta('msPerToken')-delta('genWait')),
      outsideMoEDeltaMs:round(delta('msPerToken')-delta('genMoE')),
      detailDeltaMs:{branchMix:delta('mixMs'),attentionInput:delta('inputMs'),attentionOutput:delta('outputMs'),
        stateAndSave:delta('stateMs'),remainingCore:delta('preparationMs'),draft:delta('genDraft'),head:delta('genHead'),
        moeWithoutWaiting:round(delta('genMoE')-delta('genWait'))},
      readTailPctOfSlowdown:w!==8&&delta('msPerToken')>0?round(100*delta('readTailMs')/delta('msPerToken')):null
    };
  }
}
console.log(JSON.stringify(report,null,2));
