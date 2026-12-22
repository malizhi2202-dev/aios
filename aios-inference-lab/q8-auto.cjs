// Run from the workspace root. Lab-only Qwen4 Q8 local dispatcher.
// The tokenizer and non-thinking chat template follow tools/qwen4-cpu.cjs.
'use strict';
const fs = require('node:fs');
const {spawn} = require('node:child_process');
const {createInterface} = require('node:readline');
const root = 'models/qwen4-parts';
const vocab = [], ranks = new Map();
for (const line of fs.readFileSync(root+'/tiktoken.model','utf8').trim().split(/\r?\n/)) {
  const [b, id] = line.split(' ');
  vocab[id] = Buffer.from(b, 'base64');
  ranks.set(vocab[id].toString('latin1'), +id);
}
for (const [id,t] of Object.entries(JSON.parse(fs.readFileSync(root+'/tokenizer_config.json')).added_tokens_decoder))
  vocab[id] = Buffer.from(t.content);
function encode(text) {
  const pieces = text.match(/'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu) || [];
  return pieces.flatMap(p => {
    const b = Buffer.from(p).toString('latin1');
    if (ranks.has(b)) return [ranks.get(b)];
    const a = b.split('');
    while (a.length>1) {
      let best=Infinity, at=-1;
      for(let j=1;j<a.length;j++){
        const rank=ranks.get(a[j-1]+a[j]);
        if(rank<best){best=rank;at=j-1}
      }
      if(at<0) break;
      a.splice(at,2,a[at]+a[at+1]);
    }
    return a.map(s=>ranks.get(s));
  });
}
const header = [248045,...encode('system\n'),...encode('Reasoning effort is set to off.'),248046,...encode('\n'),
  248045,...encode('user\n')];
function chat(q) {
  return [...header,...encode(q),248046,...encode('\n'),248045,...encode('assistant\n'),248068,248069];
}
function encodeRequest([id,n,q]){
  if (!q || q.length>16384) throw Error('Expected a short non-empty prompt');
  const ids=chat(q);
  if (!/^\d+$/.test(n) || +n<1 || ids.length+(+n)>2048)
    throw Error('Prompt + output limit must fit in 2048 tokens');
  return [id,n,...ids].join(' ')+'\n';
}

function bounded(s,min,max,name) {
  if(!/^\d+$/.test(s) || +s<min || +s>max)throw Error(name+' expects '+min+'..'+max);
  return +s;
}
function mode(s) {
  if(!['auto','latency','throughput'].includes(s))throw Error('expected auto, latency or throughput');
  return s;
}
// Leave explicit settings and other experimental layouts alone. The native
// loader, not the JS dispatcher, measures current physical memory.
function tuneQ8(env) {
  if (env.AIOS_LAB_IQ3_37 !== undefined || env.AIOS_LAB_GSQ_LAYERS !== undefined ||
      env.AIOS_CPU_Q8_MMAP === '1' || env.AIOS_CPU_RESIDUAL_DIR !== 'off') return;
  env.AIOS_LAB_MTP_BATCH ??= '1';
  if (env.AIOS_CPU_EXPERT_MIB === undefined && env.AIOS_LAB_STAGE_CACHE === undefined &&
      env.AIOS_LAB_STAGE_TRACE === undefined && env.AIOS_LAB_LAYER_SLOTS !== '1' &&
      env.AIOS_LAB_Q8_GLOBAL !== '1' && env.AIOS_CPU_REBALANCE !== '1') {
    env.AIOS_LAB_Q8_SLOTS ??= 'auto';
  }
}
function main() {
  const argv=process.argv.slice(2);
  const set=argv.find(s=>s.startsWith('--set='))?.slice(6);
  const log=argv.includes('--trace')||!!set;
  const limit=bounded(argv.find(s=>s.startsWith('--limit='))?.slice(8)??64,1,2047,'limit');
  if(argv.some(s=>!/^--(set=.+|limit=\d+|trace)$/.test(s)))throw Error('Use --set=FILE, --limit=N or --trace');
  const env={AIOS_Q4_MTP:'output/qwen4-mtp-q8-v1',AIOS_LAB_Q8_DX12:'head',
    AIOS_LAB_HOT_PROFILE:'docs/benchmark/inference-sets/records/0066-q8-hot/routes.tsv',
    AIOS_LAB_HOT_K:'auto',AIOS_LAB_Q8_DENSE:'1',AIOS_CPU_RESIDUAL_DIR:'off',
    AIOS_Q4_PRELOAD:'off',AIOS_QWEN4_PREFILL:'chunked',AIOS_LAB_KV:'fp32',
    ...process.env,AIOS_CPU_PREFIX:header.join(','),AIOS_LAB_Q8_FRAMES:'1'};
  env.AIOS_CPU_JOINT??='1';
  env.AIOS_LAB_Q8_ASYNC??=env.AIOS_LAB_Q8_DENSE;
  tuneQ8(env);
  if((env.AIOS_CPU_WEIGHTS??'q8')!=='q8'||env.AIOS_CPU_JOINT!=='1'||env.AIOS_LAB_Q8_DX12!=='head')
    throw Error('q8-auto needs Q8 joint DX12 head mode');
  let policy=mode(env.AIOS_LAB_Q8_POLICY??'auto');
  let wideAt=bounded(env.AIOS_LAB_WIDE_AT??8,2,8,'wide-at');
  // A 2 ms Windows timer can wake 10+ ms late. Without a requested
  // delay, coalesce lines already available in the current event loop.
  let wait=env.AIOS_LAB_BATCH_MS===undefined?null:bounded(env.AIOS_LAB_BATCH_MS,0,1000,'wait');
  const max=bounded(env.AIOS_CPU_WAVE??8,1,8,'AIOS_CPU_WAVE');
  function frame(items,profile=policy) {
    if(!items.length||items.length>max)throw Error('batch exceeds AIOS_CPU_WAVE');
    return '@batch '+items.length+' '+mode(profile)+' '+wideAt+'\n'+items.join('');
  }
  // Batch column fixes arrival windows for reproducible offline tests.
  // An optional eighth column selects a manual profile for that batch.
  const frames=[];
  if(set) {
    let current;
    for(const row of fs.readFileSync(set,'utf8').trim().split(/\r?\n/).slice(1)){
      const [batch,id,,n,,,q,profile=policy]=row.split('\t');
      if(!/^\d+$/.test(id)||!/^\d+$/.test(batch))throw Error('invalid batch or id');
      if(!current||current.id!==batch){
        if(current)frames.push(frame(current.items,current.profile));
        current={id:batch,profile,items:[]};
      }
      if(profile!==current.profile)throw Error('mixed policies in a batch');
      current.items.push(encodeRequest([id,n,q]));
    }
    if(!current)throw Error('empty set');
    frames.push(frame(current.items,current.profile));
  }
  const child=spawn(env.AIOS_QWEN4_EXE||'output/aios-lab/release/aios-lab.exe',
    ['waves',root,'output/qwen4-q8-v1','96',String(max)],{env,stdio:['pipe','pipe','inherit']});
  let terminal,timer,id=0,queue=[],closing=false,queuedAt=0;
  function cancelTimer() {
    if(wait===null)clearImmediate(timer);
    else clearTimeout(timer);
    timer=undefined;
  }
  function flush() {
    cancelTimer();
    if(!queue.length)return;
    const payload=frame(queue);
    if(log)console.error('queue_lanes='+queue.length+' wait_ms='+(performance.now()-queuedAt).toFixed(3));
    queue=[];
    if(!child.stdin.write(payload))terminal?.pause();
  }
  child.stdin.on('drain',()=>terminal?.resume());
  child.stdin.on('error',e=>{if(e.code!=='EPIPE')throw e});
  child.on('error',e=>{console.error(e.message);process.exitCode=1;});
  child.on('close',code=>{
    closing=true;cancelTimer();terminal?.close();process.stdin.pause();
    if(code!==0)process.exitCode=code||1;
  });
  createInterface({input:child.stdout}).on('line',line=>{
    if(log)console.log(line);
    else if(/^(schedule=|preload_ready )/.test(line))console.error(line);
    if(!line.startsWith('done='))return;
    const ids=JSON.parse(line.split(' tokens=')[1]);
    if(!log&&[248044,248046].includes(ids.at(-1)))ids.pop();
    const text=Buffer.concat(ids.map(i=>vocab[i])).toString();
    console.log(JSON.stringify({id:+line.match(/^done=(\d+)/)[1],text}));
  });
  if(set){child.stdin.end(frames.join(''));return;}
  terminal=createInterface({input:process.stdin,crlfDelay:Infinity});
  terminal.on('line',q=>{
    if(closing||!q.trim())return;
    try{
      if(q.startsWith('/')){
        flush();
        const cmd=q.trim().slice(1);
        if(cmd==='exit'){terminal.close();return;}
        if(cmd.startsWith('wide-at '))wideAt=bounded(cmd.slice(8),2,8,'wide-at');
        else if(cmd==='wait auto')wait=null;
        else if(cmd.startsWith('wait '))wait=bounded(cmd.slice(5),0,1000,'wait');
        else policy=mode(cmd);
        console.error('policy='+policy+' wide_at='+wideAt+' wait_ms='+(wait??'auto'));
        return;
      }
      const encoded=encodeRequest([id,limit,q]);
      if(!queue.length){
        queuedAt=performance.now();
        timer=wait===null?setImmediate(flush):setTimeout(flush,wait);
      }
      queue.push(encoded);id++;
      if(queue.length===max||wait===0)flush();
    }catch(e){console.error(e.message);process.exitCode=1;}
  });
  terminal.on('close',()=>{
    if(closing)return;
    closing=true;flush();child.stdin.end();
  });
}
if (require.main===module) main();
module.exports={tuneQ8};

