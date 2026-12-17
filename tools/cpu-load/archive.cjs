const fs=require('node:fs'),path=require('node:path'),cp=require('node:child_process');
const crypto=require('node:crypto'),assert=require('node:assert/strict');
const root=process.argv[2]||'output/cpu-load';
const read=f=>fs.readFileSync(f,'utf8').trim();
const block=Buffer.allocUnsafe(4*1024*1024);
function sha(f){
 const h=crypto.createHash('sha256'),fd=fs.openSync(f,'r');
 try{
  for(;;){
   const n=fs.readSync(fd,block,0,block.length,null);
   if(!n)return h.digest('hex');
   h.update(block.subarray(0,n));
  }
 }finally{fs.closeSync(fd)}
}
const set=read(root+'/set.txt');
const high=fs.existsSync(root+'/high.txt');
const dir=path.dirname(set)+'/records/'+path.basename(set).slice(0,4)+'-cpu-load'+(high?'-high':'');
const tools='tools/cpu-load';
const check=arg=>cp.execFileSync('node',[tools+'/check.cjs',arg],{encoding:'utf8'});
assert(!fs.existsSync(dir));
for(const line of read(root+'/frozen.txt').split(/\r?\n/)){
 const [expected,file]=line.split('  ');assert.equal(sha(file),expected,file);
}
assert(fs.existsSync(root+'/summary.json'));
check(root);
const iso=['prior','chain'].map(s=>read(root+'/isolation-'+s+'.log'));
for(const s of iso){
 assert(s.includes('exit=0'));
 const r=s.match(/cancelled_after=(\d+) same_workspace_hit=(\d+) cross_workspace_hits=0/);
 assert(r&&+r[1]>=4&&+r[2]>0);
}
assert.equal(iso[0].split('confirmed=')[1],iso[1].split('confirmed=')[1]);
assert(iso[0].includes('confirmed='));
for(const n of ['host','no-default'])assert(read(root+'/'+n+'-test.log').includes('test result: ok.'));
const files=['set.txt','frozen.txt','host-test.log','no-default-test.log','build.log','summary.json','report.html','prices.json','width.tsv','width.err','width-build.log'];
for(const run of ['first','reverse','isolation-prior','isolation-chain'])files.push(run+'.log',run+'.csv');
if(high)files.push('high.txt');
for(const arm of ['first','reverse'])for(let stage=0;stage<(high?15:41);stage++)files.push(arm+'-'+String(stage).padStart(2,'0')+'.txt');
for(const f of files)assert(fs.statSync(root+'/'+f).size>0,f);
fs.mkdirSync(dir);
for(const f of files)fs.copyFileSync(root+'/'+f,dir+'/'+f,fs.constants.COPYFILE_EXCL);
if(!high)for(const file of ['smoke.log','first-00.txt','first-01.txt']){
 fs.copyFileSync(root+'/smoke/'+file,dir+'/smoke-'+file,fs.constants.COPYFILE_EXCL);
}
fs.writeFileSync(dir+'/.gitignore','!*.log\n');
fs.writeFileSync(dir+'/.gitattributes','* -text\n');
const evidence=fs.readdirSync(dir).map(f=>dir+'/'+f).concat(set,fs.readdirSync(tools).map(f=>tools+'/'+f));
fs.writeFileSync(dir+'/sha256.txt',evidence.sort().map(f=>sha(f)+'  '+f).join('\n')+'\n',{flag:'wx'});
assert.equal(check(root),check(dir));
console.log(dir,evidence.length,'verified files');


