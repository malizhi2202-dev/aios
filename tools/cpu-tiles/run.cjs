const cp=require('child_process'),fs=require('fs'),path=require('path'),crypto=require('crypto'),assert=require('assert/strict');
const root='output/cpu-tiles/',stage=process.argv[2]||'fresh',dir=root+stage+'/';
assert(['fresh','transfer'].includes(stage));
const small=stage==='transfer';
const {models,encode}=require('./prompt.cjs');
const model=path.resolve(models[+small]);
const env={...process.env,AIOS_CPU_THREADS:'12',AIOS_CPU_REPACK:'1',AIOS_CPU_FORECAST:'3',HEAD_MODE:'adaptive',SMALL_SHARE:'0',MATRIX_AUDIT:'0'};
for(const k of ['AIOS_CPU_NO_PIN','AIOS_CPU_AVX2_ONLY','CHAIN','SMOKE','REVERSE_ORDER','FFN_PIPE','ROUTE_MAP','CALIBRATE'])delete env[k];
const old='output/cpu-route/';
const home=k=>k==='main'?'output/cpu-pipe/':k==='route'?old:root;
const exe=k=>path.resolve(home(k)+'target-'+k+'/release/examples/'+(k==='tiles'&&small?'transfer':'paired_cpu')+'.exe');
const plan=require('./plan.cjs')[small?'transfer':'plan'];
const buf=Buffer.allocUnsafe(4*1024*1024);
function sha(f){
 const fd=fs.openSync(f,'r'),h=crypto.createHash('sha256');
 try{for(;;){const n=fs.readSync(fd,buf,0,buf.length,null);if(!n)break;h.update(buf.subarray(0,n));}}finally{fs.closeSync(fd)}
 return h.digest('hex');
}
assert(fs.readFileSync(root+'verify-tiles/load.log','utf8').includes('completed=64 cross=0'));
fs.mkdirSync(dir);
assert.equal(sha(models[0]),'3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597');
assert.equal(sha(models[1]),'ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a');
fs.writeFileSync(dir+'plan.json',JSON.stringify(plan,null,2)+'\n');
const files=[...models,dir+'plan.json',root+'heads.bin',root+'tails.bin','tools/New-InferenceSet.cjs','tools/cpu-tiles/run.cjs','tools/cpu-tiles/run.ps1'];
files.push(old+'route.dat',root+'target-tiles/release/examples/'+(small?'paired_cpu':'transfer')+'.exe',...['prepare.cjs','plan.cjs','prompt.cjs','policy.rs','pair.rs','test.rs','trace.rs','transfer.rs','bank.cjs','build.ps1'].map(f=>'tools/cpu-tiles/'+f));
const previous=new Map(fs.readFileSync(old+'fresh/frozen.txt','utf8').trim().split(/\r?\n/).map(line=>line.split('  ').reverse()));
for(const arm of ['main','route','tiles']){
 files.push(exe(arm));
 const p=home(arm)+arm+'/';for(const f of fs.readdirSync(p,{recursive:true})){if(fs.statSync(p+f).isFile())files.push(p+f);}
}
for(const f of files.filter(p=>p.startsWith(old)||p.includes('target-main')||p.includes('target-route')||p.startsWith('output/cpu-pipe/'))){
 const key=path.relative('.',f).replaceAll('\\','/');assert.equal(sha(f),previous.get(key),key);
}
fs.writeFileSync(dir+'frozen.txt',files.map(f=>sha(f)+'  '+path.relative('.',f).replaceAll('\\','/')).join('\n')+'\n');
const set=small?fs.readFileSync(root+'fresh/set.txt','utf8').trim():cp.execFileSync('node',['tools/New-InferenceSet.cjs'],{encoding:'utf8'}).trim();
fs.copyFileSync(set,dir+'set.tsv',fs.constants.COPYFILE_EXCL);fs.writeFileSync(dir+'set.txt',set+'\n');
for(const f of ['heads.bin','tails.bin'])fs.copyFileSync(root+f,dir+f);
fs.writeFileSync(dir+'prompts.tsv',encode(set),{flag:'wx'});
let seq=0;
const event=line=>fs.appendFileSync(dir+'events.txt',line+' '+new Date().toISOString()+'\n');
function run({arm,round,commands}){
 return new Promise((resolve,reject)=>{
  const k=arm+round;
  const child=cp.spawn(exe(['main','route'].includes(arm)?arm:'tiles'),[model],{cwd:dir,windowsHide:true,env:{...env,TILE_MODE:arm,FFN_PIPE:'base',...(arm==='route'?{ROUTE_MAP:path.resolve(old+'route.dat')}:{})}});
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
     const tokens=msg.split('\n').filter(l=>l.startsWith('ROW')).reduce((t,l)=>t+JSON.parse(l.split('\t')[small?3:8]).length,0);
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
