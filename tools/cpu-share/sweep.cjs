const cp=require('child_process'),fs=require('fs'),path=require('path'),crypto=require('crypto'),assert=require('assert/strict');
const root='output/cpu-share/',stage=process.argv[2];
assert(['pilot','ablate','formal','audit'].includes(stage));
const dir=root+stage+'/';
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const model=path.resolve('models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf');
const env={...process.env,AIOS_CPU_THREADS:'12',AIOS_CPU_REPACK:'1',AIOS_CPU_FORECAST:'3',HEAD_MODE:'adaptive'};
for(const k of ['AIOS_CPU_NO_PIN','AIOS_CPU_AVX2_ONLY','CHAIN','SMOKE','REVERSE_ORDER'])delete env[k];
const arms=stage==='pilot'?['main','dev']:stage==='ablate'?['dev','opt']:stage==='audit'?['opt']:['main','dev','opt'];
const exe=k=>path.resolve(root+'target-'+k+'/release/examples/paired_cpu.exe');
fs.mkdirSync(dir);
const hash=crypto.createHash('sha256');const fd=fs.openSync(model,'r'),buf=Buffer.alloc(4*1024*1024);
for(;;){const n=fs.readSync(fd,buf,0,buf.length,null);if(!n)break;hash.update(buf.subarray(0,n));}fs.closeSync(fd);
const mh=hash.digest('hex');assert.equal(mh,'3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597');
const files=[root+'heads.bin',root+'tails.bin','tools/New-InferenceSet.cjs','tools/cpu-share/sweep.cjs'];
for(const arm of arms){
 files.push(exe(arm));
 const p=root+arm+'/';for(const f of fs.readdirSync(p,{recursive:true})){if(fs.statSync(p+f).isFile())files.push(p+f);}
}
fs.writeFileSync(dir+'frozen.txt',[mh+'  '+model,...files.map(f=>sha(f)+'  '+path.relative('.',f).replaceAll('\\','/'))].join('\n')+'\n');
if(stage==='formal'){
 const set=cp.execFileSync('node',['tools/New-InferenceSet.cjs'],{encoding:'utf8'}).trim();
 fs.copyFileSync(set,root+'set.tsv',fs.constants.COPYFILE_EXCL);fs.writeFileSync(dir+'set.txt',set+'\n');
}
const procs={};
function start(k){
 const child=cp.spawn(exe(k),[model],{env:{...env,MATRIX_AUDIT:stage==='audit'?'1':'0'},cwd:root,windowsHide:true});
 procs[k]=child;
 const out=dir+k+'.log';let msg='';
 child.stderr.on('data',b=>fs.appendFileSync(dir+k+'.err',b));
 child.stdout.setEncoding('utf8');
 child.stdout.on('data',data=>{
  msg+=data;if(msg.endsWith('READY\n')||msg.endsWith('END\n')){
   fs.appendFileSync(out,msg);
   child.next(msg);msg='';
  }
 });
 child.on('error',e=>{throw e});
 child.on('close',code=>{if(code!==0||msg.length)throw Error(k+' exit '+code);fs.appendFileSync(dir+'events.txt','exit '+k+' '+code+'\n');});
 fs.appendFileSync(dir+'events.txt','start '+k+' '+child.pid+' '+new Date().toISOString()+'\n');
 return new Promise(resolve=>child.next=resolve);
}
let seq=0;
async function call(k,cmd){
 const text=await new Promise(resolve=>{procs[k].next=resolve;procs[k].stdin.write(cmd+'\n');});
 const h=text.split('\n')[0].split('\t');assert.equal(h[1],cmd);
 const tokens=text.split('\n').filter(s=>s.startsWith('ROW')).reduce((a,s)=>a+JSON.parse(s.split('\t')[8]).length,0);
 const str=[seq++,new Date().toISOString(),k,cmd,(tokens*1e6/+h[2]).toFixed(2),h.slice(3,7).join('/')].join('\t');
 fs.appendFileSync(dir+'order.tsv',str+'\n');console.log(str);
}
async function go(){
 for(const arm of arms)await start(arm);
 for(const k of arms)await call(k,'warm 8 8');
 if(stage==='pilot'){
   for(const c of [4,8])for(let r=0;r<4;r++)for(const k of r%2?[...arms].reverse():arms)await call(k,'fix '+c+' '+c);
 }
 if(stage==='ablate'){
   for(const c of [4,8])for(let r=0;r<2;r++)for(const k of r%2?[...arms].reverse():arms)await call(k,'fix '+c+' '+c);
 }
 if(stage==='audit')for(const c of [4,8,48])await call('opt','fix '+c+' '+c);
 if(stage==='formal'){
  for(let r=0;r<2;r++){
   const order=r?[...arms].reverse():arms;
   for(const c of [4,8])for(const k of order)await call(k,'fix '+c+' '+c);
   for(const c of [4,8])for(const k of order)await call(k,'set '+c+' 32');
   for(const k of order)if(k!=='main')for(const c of [48,64])await call(k,'set '+c+' 96');
  }
 }
 for(const k of arms)procs[k].stdin.end('done\n');
}
go().catch(err=>{console.error(err);for(const p of Object.values(procs))p.stdin.end('done\n');process.exitCode=1;});
