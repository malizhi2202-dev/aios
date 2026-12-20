// Run at repo root, with binaries from frozen.csv. Writes only new logs.
const fs=require('node:fs'), os=require('node:os'), {spawn}=require('node:child_process');
const {createInterface}=require('node:readline'), {models,encode}=require('../../../../../tools/cpu-tiles/prompt.cjs');
const dir=__dirname+'/', src=dir+'../../0057-pressure57.tsv',bin='output/resident-auto/release/examples/';
const ids=encode(src).trim().split('\n');
const write=(file,s)=>fs.writeFileSync(dir+file,s,{flag:'wx'});
const set=fs.readFileSync(src,'utf8').trim().split('\n').map((l,i)=>i?l.replace(/^(\d+\t\d+\t\d+\t)\d+/,'$116'):l).join('\n')+'\n';
if(!fs.existsSync(dir+'fixed.tsv')){write('fixed.tsv',set);write('gguf.ids',ids.join('\n')+'\n')}
async function run(size,mode,round){
  const big=size==='35B',name=size+'-'+mode+round;
  const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
  Object.assign(env,big?{AIOS_QWEN4_EXE:bin+'qwen4.exe',AIOS_CPU_WEIGHTS:'q4',AIOS_CPU_JOINT:'1',
    AIOS_Q4_MTP:'output/qwen4-mtp-q4-v1',AIOS_CPU_HEADER:'0',AIOS_Q4_MMAP:'1',AIOS_Q4_THREADS:'8',
    AIOS_QWEN4_PREFILL:'chunked',AIOS_Q4_PRELOAD:mode,AIOS_CPU_WAVE:'1'}:
    {AIOS_CPU_TILE_MODE:'matrix',AIOS_GGUF_PRELOAD:mode});
  const args=big?['tools/qwen4-cpu.cjs','--set='+dir+'fixed.tsv','16','256']:
    ['resident',models[size==='4B'?0:1],'16','8',...(size==='4B'?[models[1]]:[])];
  const fd=fs.openSync(dir+name+'.jsonl','wx'), start=performance.now();
  function log(line){fs.writeSync(fd,JSON.stringify({ms:performance.now()-start,free:os.freemem(),line})+'\n')}
  log({args,env:Object.fromEntries(Object.entries(env).filter(([k])=>k.startsWith('AIOS_')))});
  const child=spawn(big?process.execPath:bin+'guide.exe',args,{env});
  let results=0;
  for(const stream of [child.stdout,child.stderr])createInterface({input:stream}).on('line',line=>{
    log(line);
    if(/^result |^done=/.test(line))results++;
  });
  if(!big){
    const batches=[2,4,8].flatMap(w=>Array.from({length:32/w},(_,i)=>ids.slice(i*w,(i+1)*w).join('|')));
    child.stdin.end([...ids,...batches,''].join('\n')+'\n');
  }else child.stdin.end();
  const code=await new Promise(resolve=>child.on('close',resolve));
  log({code,results});fs.closeSync(fd);
  console.log(name,code,results,Math.round(performance.now()-start));
  if(code!==0||results!==(big?32:60))throw Error(name);
}
if(process.argv[2]==='recheck'){
  (async()=>{await run('35B','off',4); await run('35B','auto',5)})();
}else (async()=>{for(const size of process.argv.slice(2))for(const [i,m] of ['off','auto','auto','off'].entries())await run(size,m,i)})();
