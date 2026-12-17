const fs=require('fs'),path=require('path'),assert=require('assert/strict'),cp=require('child_process'),crypto=require('crypto');
const root='output/cpu-share',tools='tools/cpu-share';
const read=f=>fs.readFileSync(f,'utf8').trim();
const hashes=new Map(),buf=Buffer.allocUnsafe(4*1024*1024);
function hash(file){
 if(hashes.has(file))return hashes.get(file);
 const sum=crypto.createHash('sha256'),fd=fs.openSync(file,'r');
 try{for(;;){const n=fs.readSync(fd,buf,0,buf.length,null);if(n===0)break;sum.update(buf.subarray(0,n));}}finally{fs.closeSync(fd)}
 const value=sum.digest('hex');hashes.set(file,value);return value;
}
for(const second of [false,true]){
 const stages=second?['holdout']:['pilot','ablate','audit','formal','confirm'];
 const set=read(root+'/'+(second?'holdout':'formal')+'/set.txt');
 const dir=path.dirname(set)+'/records/'+path.basename(set).slice(0,4)+'-cpu-share';
 assert(!fs.existsSync(dir));
 const check=p=>cp.execFileSync('node',[tools+'/check.cjs',p,...second?['--holdout']:[]],{encoding:'utf8'});
 const expected=check(root);
 const files=second?['holdout-summary.json','report-holdout.html']:['summary.json','set.tsv','report.html'];
 for(const stage of stages){
  const p=root+'/'+stage;
  for(const line of read(p+'/frozen.txt').split(/\r?\n/)){
   const [h,f]=line.split('  ');assert.equal(hash(f),h,f);
  }
  for(const f of fs.readdirSync(p))if(!f.endsWith('.bin'))files.push(stage+'/'+f);
  if(['formal','holdout','confirm'].includes(stage))for(const x of ['.err','.out','.csv','.time'])files.push(stage+x);
 }
 if(second){
   const verify='/verify-pick/';
   files.push('pick-run.cjs');
   for(const f of fs.readdirSync(root+verify))if(!f.endsWith('.bin'))files.push('verify-pick/'+f);
   for(const f of ['host.log','core.log'])assert(read(root+verify+f).includes('test result: ok.'));
   assert(read(root+verify+'load.log').includes('completed=64 cross=0 same='));
   assert(read(root+verify+'isolation.log').includes('cross_workspace_hits=0'));
 }else{
   for(const f of fs.readdirSync(root+'/tile-audit'))files.push('tile-audit/'+f);
   assert.equal(hash(root+'/target-tile/release/examples/paired_cpu.exe'),read(root+'/tile-audit/binary.sha').toLowerCase());
   cp.execFileSync('node',[tools+'/meter-check.cjs',root]);
 }
 for(const a of second?['main','dev','pick']:['main','dev','opt','tune','elastic','tile'])files.push(a+'-build.log');
 for(const f of files)assert(fs.existsSync(root+'/'+f),f);
 fs.mkdirSync(dir);
 for(const f of files){
   fs.mkdirSync(path.dirname(dir+'/'+f),{recursive:true});
   fs.copyFileSync(root+'/'+f,dir+'/'+f,fs.constants.COPYFILE_EXCL);
 }
 fs.writeFileSync(dir+'/.gitignore','!*.log\n!*.err\n!*.out\n');
 fs.writeFileSync(dir+'/.gitattributes','* -text\n');
 const paths=[set,...files.map(f=>dir+'/'+f),dir+'/.gitignore',dir+'/.gitattributes',...fs.readdirSync(tools).map(f=>tools+'/'+f)];
 fs.writeFileSync(dir+'/sha256.txt',paths.sort().map(f=>hash(f)+'  '+f).join('\n')+'\n');
 assert.equal(check(dir),expected);
 console.log(dir,paths.length,'verified hashes and summary');
}
