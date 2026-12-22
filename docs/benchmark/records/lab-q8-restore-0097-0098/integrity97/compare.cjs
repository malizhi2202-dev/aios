// Read-only. Compare all 108-slot runs against the two original passes.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {execFileSync}=require('node:child_process');
process.chdir(path.resolve(__dirname,'../../../../..'));
const read=f=>fs.readFileSync(f,'utf8').trim().split(/\r?\n/);
const sha=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const records='docs/benchmark/records/';
const old='docs/benchmark/inference-sets/records/0097-q8-mtp/';
const runs=path.resolve(__dirname,'../solo97')+'/';
const select=(lines,key)=>lines.filter(l=>l.startsWith(key+'='));
const get=(l,k)=>{
 const m=l.match(new RegExp('(?:^| )'+k+'=([^ ]+)'));
 assert(m,k);return m[1];
};
const sum=(ls,k)=>ls.reduce((s,l)=>s+Number(get(l,k)),0);
const round=n=>+n.toFixed(5);
function signature(ls,key){
  return select(ls,key).map(l=>{
    if(key==='done')return l.replace(/ ttft=.* tokens=/,' ');
    if(key==='wave')return l.split(' times=')[0].replace(/ (first|last|wait_ms|moe_ms|draft_ms)=[^ ]+/g,'');
    return l.replace(/ (load_ms|upload_ms|init_ms|hot_wait_ms|hot_busy_ms|dense_wait_ms|cold_join_ms|cold_compute_ms|read_ms|hit_ms|cold_ms|dense_ms|single_ms)=[^ ]+/g,'');
  });
}
function compare(ref,lines){
  assert.equal(JSON.parse(lines.at(-1)).status,0);
  for(const key of ['waves','hot_k','dx12_device','dx12_mode','request','done','schedule','wave','mtp_batch','moe',
      'reuse_wave','kv_direct','dense_calls','dx12_calls','cold_jobs','hot_dispatches','hot_batches','q8_chain'])
    assert.deepEqual(signature(lines,key),signature(ref,key),key);
  for(const [key,fields] of Object.entries({phase:['pre_miss','pre_fuse','gen_miss','gen_fuse'],core:['stage','calls','rows','snapshots']})){
    const summary=ls=>select(ls,key).map(l=>fields.map(k=>get(l,k)));
    assert.deepEqual(summary(lines),summary(ref),key);
  }
}
function times(lines){
  const gen=k=>select(lines,k).filter(l=>l.includes(' stage=gen '));
  const raw=select(lines,'wave'),phase=select(lines,'phase'),moe=gen('moe');
  const n=sum(raw,'decoded'),runs=select(lines,'waves').length;
  const sec=sum(raw,'last')-sum(raw,'first');
  const reads=sum(moe,'cold'),miss=sum(phase,'gen_miss'),fused=sum(phase,'gen_fuse');
  assert.equal(reads+fused,miss);
  const t=k=>round(sum(phase,k)/n);
  return {runs,rate:round(n/sec),msPerToken:round(sec*1000/n),missesPerRun:miss/runs,
    decodedPerRun:n/runs,genWaitMs:t('gen_wait'),pleMs:round(sum(gen('core'),'ple')/1e6/n),
    meanReadMs:reads?round(sum(moe,'read_ms')/reads):null,
    readTailMsPerToken:reads?round(sum(gen('overlap'),'tail_ns')/1e6/n):null,
    fusedJobsPerRun:fused/runs,meanFusedComputeMs:fused?round(sum(select(lines,'cold_jobs'),'cold_compute_ms')/fused):null,
    attentionMs:round(['lin_in','lin_out','full_in','full_out'].reduce((s,k)=>s+sum(gen('core'),k),0)/1e6/n)};
}
const before=read(records+'cache-cleanup-0034-0036/inventory.csv').slice(1);
const removed=before.map(l=>l.split('"')[1].replaceAll('\\','/'));
assert.equal(removed.length,163);
assert(removed.every(f=>/^D:\/ai\/aios\/output\/cpu-00(34\/columns|36\/mixed)\//i.test(f)));
const trimmed=read(records+'cache-trim-0037/removed-hashes.tsv');
const recorded=require('../solo97/verified.json');
const current=JSON.parse(execFileSync(process.execPath,[runs+'verify.cjs'],{encoding:'utf8'}));
assert.deepEqual(current,recorded);
const report={removed0034and0036:removed.length,removed0037:trimmed.length,activeBuild:current,comparison:{}};
for(const w of [1,2,4,8]){
  const key='cpu'+w,first=read(old+key+'_1.txt'),second=read(old+key+'_2.txt');
  const orig=JSON.parse(first[0]);
  const tag=w===8?'auto8_1':'direct'+w;
  const now=read(runs+tag+'.txt'),head=JSON.parse(now[0]);
  const earlier=read(runs+'../'+key+(w===1?'_3':'_1')+'.txt');
  const auto=JSON.parse(read(runs+'auto'+w+'_1.txt')[0]);
  assert.equal(get(select(now,'waves')[0],'cap'),'108');
  compare(first,second);compare(first,earlier);compare(first,now);
  assert.deepEqual(head.args,orig.args);
  assert.deepEqual(head.opts,{...orig.opts,AIOS_QWEN4_EXE:'output/aios-lab/release/aios-lab.exe',...(w===1?{AIOS_LAB_PLE_STATS:'1'}:{})});
  const artifacts={};
  for(const [file,h] of Object.entries(orig.hashes)){
    if(file.startsWith('output/aios-lab/')){
      const name=path.basename(file);artifacts[name]=h;
      assert.equal(sha(file),auto.hashes[file]);
      assert.equal(sha(file),head.hashes?.[file]??(file.endsWith('.exe')?head.exe:head.dll).toLowerCase());
    }else assert.equal(sha(file),h,file);
  }
  report.comparison[w]={tag,artifacts,start:read(old+key+'_1.csv')[0].split(',')[0],
    verifiedRequests:select(first,'done').length,historical:times(first.concat(second)),previous:times(earlier),current:times(now)};
}
console.log(JSON.stringify(report,null,2));
