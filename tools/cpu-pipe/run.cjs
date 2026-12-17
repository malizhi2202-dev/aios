const cp=require('child_process'),fs=require('fs'),path=require('path'),crypto=require('crypto'),assert=require('assert/strict');
const root='output/cpu-pipe/',stage='fresh',dir=root+stage+'/';
const model=path.resolve('models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf');
const env={...process.env,AIOS_CPU_THREADS:'12',AIOS_CPU_REPACK:'1',AIOS_CPU_FORECAST:'3',HEAD_MODE:'adaptive',SMALL_SHARE:'0',MATRIX_AUDIT:'0'};
for(const k of ['AIOS_CPU_NO_PIN','AIOS_CPU_AVX2_ONLY','CHAIN','SMOKE','REVERSE_ORDER','FFN_PIPE'])delete env[k];
const arms=['main','flow','cache','dynamic','stream','all','lean'];
const exe=k=>path.resolve(root+'target-'+k+'/release/examples/paired_cpu.exe');
const commands=k=>['warm 8 8','set 1 32','set 4 32','set 8 96',...(k==='main'?[]:['set 48 96','set 64 96'])];
const plan=[...arms,...[...arms].reverse()].map((arm,i)=>({arm,round:Math.floor(i/arms.length),commands:commands(arm)}));
const buf=Buffer.allocUnsafe(4*1024*1024);
function sha(f){
 const fd=fs.openSync(f,'r'),h=crypto.createHash('sha256');
 try{for(;;){const n=fs.readSync(fd,buf,0,buf.length,null);if(!n)break;h.update(buf.subarray(0,n));}}finally{fs.closeSync(fd)}
 return h.digest('hex');
}
for(const k of arms.slice(2))assert(fs.readFileSync(root+'test/'+k+'.log','utf8').includes('checked flags='));
fs.mkdirSync(dir);
assert.equal(sha(model),'3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597');
fs.writeFileSync(dir+'plan.json',JSON.stringify(plan,null,2)+'\n');
const files=[model,dir+'plan.json',root+'heads.bin',root+'tails.bin','tools/New-InferenceSet.cjs','tools/cpu-pipe/run.cjs','tools/cpu-pipe/run.ps1'];
for(const arm of ['main','flow','pipe']){
 files.push(exe(arm));
 const p=root+arm+'/';for(const f of fs.readdirSync(p,{recursive:true})){if(fs.statSync(p+f).isFile())files.push(p+f);}
}
fs.writeFileSync(dir+'frozen.txt',files.map(f=>sha(f)+'  '+path.relative('.',f).replaceAll('\\','/')).join('\n')+'\n');
const set=cp.execFileSync('node',['tools/New-InferenceSet.cjs'],{encoding:'utf8'}).trim();
fs.copyFileSync(set,dir+'set.tsv',fs.constants.COPYFILE_EXCL);fs.writeFileSync(dir+'set.txt',set+'\n');
for(const f of ['heads.bin','tails.bin'])fs.copyFileSync(root+f,dir+f);
let seq=0;
const event=line=>fs.appendFileSync(dir+'events.txt',line+' '+new Date().toISOString()+'\n');
function run({arm,round,commands}){
 return new Promise((resolve,reject)=>{
  const k=arm+round;
  const child=cp.spawn(exe(['main','flow'].includes(arm)?arm:'pipe'),[model],{cwd:dir,windowsHide:true,env:{...env,FFN_PIPE:arm}});
  event('start '+k+' '+child.pid);
  let i=-1,msg='';
  child.stderr.on('data',b=>fs.appendFileSync(dir+arm+'.err',b));
  child.stdout.setEncoding('utf8');
  child.stdout.on('data',b=>{
   msg+=b;
   if(!msg.endsWith(i<0?'READY\n':'END\n'))return;
   fs.appendFileSync(dir+arm+'.log',msg);
   if(i>=0){
     const h=msg.split('\n')[0].split('\t');assert.equal(h[1],commands[i]);
     const tokens=msg.split('\n').filter(l=>l.startsWith('ROW')).reduce((t,l)=>t+JSON.parse(l.split('\t')[8]).length,0);
     const line=[seq++,new Date().toISOString(),arm,h[1],(tokens*1e6/+h[2]).toFixed(2),h.slice(3,7).join('/'),round].join('\t');
     fs.appendFileSync(dir+'order.tsv',line+'\n');console.log(line);
   }
   msg='';i++;
   if(i===commands.length)child.stdin.end('done\n');
   else child.stdin.write(commands[i]+'\n');
  });
  child.on('error',reject);
  child.on('close',code=>{
    event('exit '+k+' '+code);
    if(code!==0||msg.length||i!==commands.length)reject(Error(k+' exit '+code+' command index '+i));else resolve();
  });
 });
}
(async()=>{for(const x of plan)await run(x)})().catch(e=>{console.error(e);process.exitCode=1});
