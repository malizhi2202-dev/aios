// Run at repo root. Bounded real memory changes at an elevated decision threshold.
const fs=require('node:fs'), os=require('node:os'), {spawn,fork}=require('node:child_process');
const {createInterface}=require('node:readline');
const MiB=2**20;
const free=()=>Math.floor(os.freemem()/MiB);
if(process.argv[2]==='hold'){
  if(free()<10240)throw Error('insufficient memory for bounded test');
  global.pages=Array.from({length:24},()=>Buffer.alloc(64*MiB,0x41));
  process.send(process.memoryUsage().rss);
  process.on('message',()=>process.exit(0));
  process.on('disconnect',()=>process.exit(1));
  setTimeout(()=>process.exit(2),60000);
  return;
}
const dir=__dirname+'/',ids=fs.readFileSync(dir+'gguf.ids','utf8').trim().split('\n');
const start=performance.now();
async function run(mode){
 const logFile=fs.openSync(dir+'pressure-'+mode+'.jsonl','wx');
 const log=line=>fs.writeSync(logFile,JSON.stringify({ms:performance.now()-start,freeMiB:free(),line})+'\n');
 const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
 const reserve=free()-2100;
 Object.assign(env,{AIOS_CPU_TILE_MODE:'matrix',AIOS_GGUF_PRELOAD:mode,AIOS_CPU_RESERVE_MIB:String(reserve)});
 const args=['resident','models/Qwen3-0.6B-Q4_K_M.gguf','16','8'];
 log({mode,args,reserve});
 let holder;
 async function hold(){
   holder=fork(__filename,['hold'],{stdio:['ignore','ignore','inherit','ipc']});
   const rss=await new Promise((resolve,reject)=>{holder.once('message',resolve);holder.once('exit',()=>reject(Error('hold failed')))});
   log({rss});console.log(mode,'hold',free());
 }
 async function release(){
   const end=new Promise(resolve=>holder.once('close',resolve));
   holder.send('exit');await end;holder=null;
   await new Promise(r=>setTimeout(r,500));log('released');console.log(mode,'released',free());
 }
 await hold();
 const child=spawn('output/resident-auto/release/examples/guide.exe',args,{env});
 const end=new Promise(resolve=>child.once('close',resolve));
 createInterface({input:child.stderr}).on('line',s=>{log(s);console.log(mode,s)});
 let n=0;
 try {
  for await(const line of createInterface({input:child.stdout})){
    log(line);
    if(line.startsWith('result ')) n++;
    else if(!line.startsWith('ready '))continue;
    if(n===64){child.stdin.end();break}
    if(n===8||n===24)await release();
    if(n===16)await hold();
    if(free()<8192)throw Error('stop for memory headroom');
    log({send:n});child.stdin.write(ids[n%32]+'\n');
  }
 }finally{child.stdin.end();if(holder)await release()}
 const code=await end;log({code,n});fs.closeSync(logFile);
 if(code!==0 || n!==64)throw Error('failed '+mode);
}
(async()=>{for(const m of ['off','auto'])await run(m)})();
