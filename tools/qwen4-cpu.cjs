// Run from the repository root. Plain text only, Qwen4 thinking disabled.
const fs = require('node:fs');
const { spawn } = require('node:child_process');
const { createInterface } = require('node:readline');
const root = 'models/qwen4-parts';
const forceQ4 = process.env.AIOS_CPU_WEIGHTS === 'q4';
const cache = forceQ4 ? 'output/qwen4-q4-v1' : 'output/qwen4-q8-v1';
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
const [prompt,limit='64',cap='48']=process.argv.slice(2);
if (!prompt) throw Error('Expected prompt or --set=FILE');
const stream=prompt.startsWith('--ask=');
const decoder=new TextDecoder();
const stay=prompt==='--stay';
const requests=stay ? [] : prompt.startsWith('--set=') ?
 fs.readFileSync(prompt.slice(6),'utf8').trim().split(/\r?\n/).slice(1).map(line=>{
   const [,id,,max,,,q]=line.split('\t'); return [id,max,q];
 }) : [['single',limit,stream ? prompt.slice(6) : prompt]];
const maxCap = forceQ4 ? 256 : 96;
if (!/^\d+$/.test(cap) || +cap > maxCap) throw Error(`Expert cache must be 0..${maxCap} per layer`);
function encodeRequest([id,n,q]){
  if (!q || q.length>16384) throw Error('Expected a short non-empty prompt');
  const ids=chat(q);
  if (!/^\d+$/.test(n) || +n<1 || ids.length+(+n)>2048)
    throw Error('Prompt + output limit must fit in 2048 tokens');
  return [id,n,...ids].join(' ')+'\n';
}
const encoded=requests.map(encodeRequest);
const fit=process.argv[5]?.startsWith('--fit-guide=') ? process.argv[5].slice(12) : null;
if(fit!==null && (!fit||!prompt.startsWith('--set='))) throw Error('Use --set=calibration.tsv limit slots --fit-guide=new-file');
const args=fit?['fit-guide',root,cache,cap,fit]:['decode',root,cache,cap];
const width=stay?'1':process.env.AIOS_CPU_WAVE;
if(width!==undefined){
  if(fit||stream||(!stay&&!prompt.startsWith('--set='))||!(/^[1248]$/).test(width)||+cap<8)
    throw Error('Waves need --set, width 1/2/4/8 and >=8 slots');
  args[0]='waves';
  args.push(width);
}
const env={...process.env};
if(stay && (!forceQ4 || env.AIOS_CPU_JOINT!=='1' || !env.AIOS_Q4_MTP))
  throw Error('--stay requires Q4, joint mode and AIOS_Q4_MTP');
const passes=Number(env.AIOS_Q4_PASSES??1);
if(!Number.isSafeInteger(passes)||passes<1||passes>32||(passes>1&&(!width||stay)))
  throw Error('AIOS_Q4_PASSES requires waves and 1..32 passes');
delete env.AIOS_CPU_PREFIX;
if (!fit && !width && env.AIOS_CPU_AUTO==='1') {
  env.AIOS_CPU_HEADER ??= '1';
  if (fs.existsSync('output/qwen4-mtp-q8-v1/complete'))
    env.AIOS_Q4_MTP ??= 'output/qwen4-mtp-q8-v1';
  if (fs.existsSync('output/common-cpu-v1/guide.bin'))
    env.AIOS_CPU_GUIDE ??= 'output/common-cpu-v1/guide.bin';
}
if (env.AIOS_CPU_HEADER==='1') env.AIOS_CPU_PREFIX=header.join(',');
const child=spawn(process.env.AIOS_QWEN4_EXE || 'aios-inference/target/release/examples/qwen4.exe',args,{stdio:['pipe','pipe','inherit'],env});
let input;
createInterface({input:child.stdout}).on('line',line=>{
  if (stream) {
    if (line.startsWith('request=')) input=JSON.parse(line.split('ids=')[1]).length;
    if (line.startsWith('pos=')) {
      const [,pos,id]=line.match(/^pos=(\d+) .* next=(\d+)$/);
      if (+pos>=input-1 && +id!==248044 && +id!==248046)
        process.stdout.write(decoder.decode(vocab[id],{stream:true}));
    }
    if (line.startsWith('done=')){
      console.log(decoder.decode());
      console.error(line.split(' tokens=')[0]);
    }
    return;
  }
  if(stay){
    if(line.startsWith('resident_pid=') || line.startsWith('preload_ready ')){
      console.error(line);
      if(line.startsWith('preload_ready '))console.error('模型已加载。每行一个独立问题，输入 /exit 退出。');
    }else if(/^(preload[=_]|done=)/.test(line)){
      console.error(line.split(' tokens=')[0]);
    }
  }else console.log(line);
  if(line.startsWith('done=')){
    const ids=JSON.parse(line.split('tokens=')[1]);
    if(stay && [248044,248046].includes(ids.at(-1))) ids.pop();
    const text=Buffer.concat(ids.map(i=>vocab[i])).toString();
    console.log(stay ? text : JSON.stringify({text}));
  }
});
let terminal;
child.on('close',code=>{process.exitCode=code??1; terminal?.close(); if(stay) process.stdin.pause()});
child.stdin.on('error',e=>{if(e.code!=='EPIPE') throw e});
if(stay){
  let id=0;
  terminal=createInterface({input:process.stdin,crlfDelay:Infinity});
  terminal.on('line',q=>{
    if(q.trim()==='/exit'){terminal.close();return}
    if(!q.trim() || terminal.closed) return;
    try { child.stdin.write(encodeRequest([id++,limit,q])) }
    catch(e){console.error(e.message)}
  });
  terminal.on('close',()=>child.stdin.end());
}else{
  for(let pass=0;pass<passes;pass++)for(const line of encoded)child.stdin.write(line);
  child.stdin.end();
}
