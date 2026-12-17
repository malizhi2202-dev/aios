const fs=require('node:fs'),path=require('node:path'),cp=require('node:child_process'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const tools='tools/cpu-ffn',root='output/cpu-ffn';
const read=f=>fs.readFileSync(f,'utf8').trim();
const supplied=process.argv[2];
const set=read((supplied||root)+'/fresh/set.txt');
const out=supplied||path.dirname(set)+'/records/'+path.basename(set).slice(0,4)+'-cpu-ffn';
const hashes=new Map();
function hash(p){
 if(hashes.has(p))return hashes.get(p);
 const buf=Buffer.allocUnsafe(4*1024*1024),h=crypto.createHash('sha256'),fd=fs.openSync(p,'r');
 try{for(;;){const n=fs.readSync(fd,buf,0,buf.length,null);if(!n)break;h.update(buf.subarray(0,n));}}finally{fs.closeSync(fd);}
 const result=h.digest('hex');hashes.set(p,result);return result;
}
const stages=['replay','mixed','fresh'];
const run=(file,...args)=>cp.execFileSync(process.execPath,[tools+'/'+file+'.cjs',...args],{encoding:'utf8'}).trim();
function check(dir){
 for(const stage of stages){
   const args=stage==='fresh'?[]:['--'+stage];
   console.log(run('check',dir,...args).split('\n').at(-1));
   const html=read(dir+'/'+stage+'.html');
   assert(!/undefined|NaN|\$\{/.test(html));
   assert.equal(html.match(/<details id=/g).length,stage==='fresh'?7:1);
   for(const [,url] of html.matchAll(/href="([^"]+)"/g)){
     if(url.startsWith('#'))assert(html.includes('id="'+url.slice(1)+'"'));
     else assert(fs.existsSync(path.resolve(dir,url)),url);
   }
 }
 run('tiles',dir);run('tiles',dir,'--block');
 console.log(run('pairs',dir));
 for(const f of ['host','core','precision'])assert(read(dir+'/verify-flow/'+f+'.log').includes('test result: ok.'));
 assert(read(dir+'/verify-flow/load.log').includes('completed=64 cross=0 same='));
 assert(read(dir+'/verify-flow/isolation.log').includes('cross_workspace_hits=0'));
}
if(!supplied&&!fs.existsSync(out)){
 check(root);
 const files=['tiles.log','block.log','build.log','flow-build.log'];
 for(const stage of stages){
  for(const l of read(root+'/'+stage+'/frozen.txt').split(/\r?\n/)){
   const [h,p]=l.split('  ');assert.equal(hash(p),h,p);
  }
  files.push(stage+'-summary.json',stage+'.html');
  for(const ext of ['csv','time','err','out'])files.push(stage+'.'+ext);
 }
 assert.equal(hash(root+'/target-audit/release/examples/paired_cpu.exe'),read(root+'/pairs/binary.sha').toLowerCase());
 for(const dir of [...stages,'pairs','verify-flow']){
   for(const f of fs.readdirSync(root+'/'+dir))if(!f.endsWith('.bin'))files.push(dir+'/'+f);
 }
 fs.mkdirSync(out);
 for(const f of files){
   fs.mkdirSync(path.dirname(out+'/'+f),{recursive:true});
   fs.copyFileSync(root+'/'+f,out+'/'+f,fs.constants.COPYFILE_EXCL);
 }
 fs.writeFileSync(out+'/.gitattributes','* -text\n');
 fs.writeFileSync(out+'/.gitignore','!*.log\n!*.err\n!*.out\n');
 const inputs=[set,read(root+'/replay/set.txt'),...files.map(f=>out+'/'+f),out+'/.gitignore',out+'/.gitattributes',...fs.readdirSync(tools).map(f=>tools+'/'+f)];
 fs.writeFileSync(out+'/sha256.txt',inputs.sort().map(f=>hash(f)+'  '+f).join('\n')+'\n',{flag:'wx'});
}
hashes.clear();
const list=read(out+'/sha256.txt').split(/\r?\n/);
for(const line of list){const [h,p]=line.split('  ');assert.equal(hash(p),h,p);}
check(out);
console.log(out,list.length,'verified');
