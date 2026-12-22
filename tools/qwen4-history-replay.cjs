// Original batch layouts. The 0097 auto scheduler consumes frame IDs while
// 0098 submitted consecutive rows to an explicitly sized Lab wave.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const prefix = 'docs/benchmark/inference-sets/';
const pinnedDriver = 'tools/qwen4-cpu.cjs';
const autoDriver = 'aios-inference-lab/q8-auto.cjs';
const digest = file => createHash('sha256').update(fs.readFileSync(file)).digest('hex');

function profile(version,width) {
  assert(['0097','0098'].includes(version) && /^[1248]$/.test(width));
  const opts = {AIOS_CPU_WAVE:width,AIOS_LAB_PHASE_STATS:'1',AIOS_LAB_MOE_STATS:'1',AIOS_LAB_CORE_STATS:'1'};
  if(version==='0097') {
    const frames='records/0097-q8-mtp/frames'+(width==='8'?'':width)+'.tsv';
    return {opts,driver:autoDriver,set:prefix+(width==='1'?'0097-mtp.tsv':frames)};
  }
  Object.assign(opts,{
    AIOS_CPU_WEIGHTS:'q8', AIOS_CPU_JOINT:'1', AIOS_CPU_HEADER:'1',
    AIOS_Q4_MTP:'output/qwen4-mtp-q8-v1', AIOS_Q4_THREADS:width==='8'?'12':'10',
    AIOS_QWEN4_PREFILL:'chunked', AIOS_Q4_PRELOAD:'off', AIOS_Q4_GPU_HEAD:'0',
    AIOS_Q4_DX12:'off', AIOS_CPU_RESIDUAL_DIR:'off', AIOS_CPU_Q8_MMAP:'0',
    AIOS_CPU_VECTOR_TOP:'0', AIOS_LAB_Q8_DX12:'head', AIOS_LAB_KV:'fp32',
    AIOS_LAB_Q8_DENSE:'1', AIOS_LAB_Q8_ASYNC:'1', AIOS_CPU_WAVE_DEPTH:'auto',
    AIOS_LAB_VERIFY8:'0', AIOS_LAB_COLD_FUSE:width==='8'?'decode':'0',
    AIOS_LAB_HOT_K:'42', AIOS_LAB_QUAD_HITS:'0', AIOS_LAB_ADAPT_DEPTH:'0',
    AIOS_LAB_DRAFT_PREFETCH:'0', AIOS_LAB_HOT_PROFILE:prefix+'records/0066-q8-hot/routes.tsv',
    AIOS_LAB_Q8_Z_SPLIT:'0', AIOS_DX_VERIFY:'0', AIOS_LAB_MTP_BATCH:'1',
    AIOS_LAB_Q8_SLOTS:'104', AIOS_LAB_Q8_COMPACT:'1', AIOS_LAB_Q8_TOGETHER:'1', AIOS_LAB_Q8_SWAP:'1'
  });
  return {opts,driver:pinnedDriver,set:prefix+(width==='1'?'0098-layout.tsv':'records/0098-q8-layout/short.tsv')};
}

function plan(root,dir,version,width,argv) {
  const replay=argv.includes('--replay');
  const requested=argv.find(a=>a.startsWith('--set='))?.slice(6);
  // Explicit custom sets retain their original frame IDs, even for single-row frames.
  if(!replay && !(version==='0098' && width && requested))return null;
  if(!width)throw Error('--replay requires --wave=1|2|4|8');
  const {opts,driver,set}=profile(version,width);
  if(!replay && path.resolve(root,requested)!==path.resolve(root,set))return null;
  if(argv.filter(a=>a!=='--trace').length!==1)
    throw Error('Use --wave=1|2|4|8 with --replay or --set=FILE. Output limits come from the file.');
  const old=version==='0097'?'0097-q8-mtp/cpu':'0098-q8-layout/mix';
  const ref=path.join(root,prefix,'records',old+width+'_1.txt');
  const header=JSON.parse(fs.readFileSync(ref,'utf8').split('\n',1)[0]);
  const {AIOS_QWEN4_EXE:ignored,...expected}=header.opts;
  assert.deepEqual(opts,expected,'historical flags changed');
  const file=version==='0097'?path.join(dir,driver):path.join(root,driver);
  const tail=version==='0097'?[]:['16','96'];
  assert.deepEqual(header.args,[driver,'--set='+set,...tail]);
  for(const [name,hash] of Object.entries(header.hashes)){
    if(name.startsWith('output/aios-lab/'))continue;
    assert.equal(digest(name===driver?file:path.join(root,name)),hash,name+' differs from archived input');
  }
  return {args:[file,'--set='+set,...tail],opts};
}
module.exports={plan};
