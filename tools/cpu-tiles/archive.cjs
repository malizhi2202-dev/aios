const fs=require('fs'),path=require('path'),assert=require('assert/strict'),crypto=require('crypto'),cp=require('child_process');
const tools='tools/cpu-tiles',root='output/cpu-tiles',supplied=process.argv[2];
const read=p=>fs.readFileSync(p,'utf8').trim();
const set=read((supplied||root)+'/fresh/set.txt');
const out=supplied||path.dirname(set)+'/records/'+path.basename(set).slice(0,4)+'-cpu-tiles';
const buf=Buffer.allocUnsafe(4*1024*1024);
function hash(f){
 const fd=fs.openSync(f,'r'),h=crypto.createHash('sha256');
 try{for(;;){const n=fs.readSync(fd,buf,0,buf.length,null);if(!n)break;h.update(buf.subarray(0,n));}}finally{fs.closeSync(fd)}
 return h.digest('hex');
}
function verify(p){
 const lines=read(p).split(/\r?\n/);
 for(const line of lines){
  const [h,f]=line.split('  ');assert.equal(hash(f),h,f);
 }
 return lines.length;
}
function check(dir){
 const run=f=>cp.execFileSync(process.execPath,[tools+'/'+f+'.cjs',dir],{encoding:'utf8'}).trim();
 console.log(run('check').split('\n').at(-1));
 run('stats');console.log(run('transfer').split('\n').at(-1));
 const html=read(dir+'/report.html');
 assert(!/undefined|NaN|\$\{/.test(html));
 assert.equal(html.match(/<details id=/g).length,5);
 for(const [,url] of html.matchAll(/href="([^"]+)"/g)){
  if(url.startsWith('#'))assert(html.includes('id="'+url.slice(1)+'"'));
  else assert(fs.existsSync(path.resolve(dir,url)),url);
 }
 for(const k of ['host','core','precision'])assert(read(dir+'/verify-tiles/'+k+'.log').includes('test result: ok.'));
 assert(read(dir+'/verify-tiles/load.log').includes('completed=64 cross=0 same='));
 assert(read(dir+'/verify-tiles/isolation.log').includes('cross_workspace_hits=0'));
}
if(!supplied&&!fs.existsSync(out)){
 check(root);
 console.log('frozen',verify(root+'/fresh/frozen.txt'),verify(root+'/transfer/frozen.txt'));
 const files=['fresh.csv','fresh.err','fresh.out','fresh.time','fresh-summary.json','report.html','tiles-build.log','paired.log','transfer.csv','transfer.err','transfer.out','transfer.time','transfer-summary.json'];
 for(const sub of ['fresh','transfer','verify-tiles','smoke-big','smoke-small'])for(const f of fs.readdirSync(root+'/'+sub))if(!f.endsWith('.bin'))files.push(sub+'/'+f);
 fs.mkdirSync(out);
 for(const f of files){
  fs.mkdirSync(path.dirname(out+'/'+f),{recursive:true});
  fs.copyFileSync(root+'/'+f,out+'/'+f,fs.constants.COPYFILE_EXCL);
 }
 fs.writeFileSync(out+'/.gitattributes','* -text\n');
 fs.writeFileSync(out+'/.gitignore','!*.log\n!*.err\n!*.out\n');
 const list=[set,'docs/benchmark/inference-sets/records/0024-cpu-route/route.dat',...files.map(f=>out+'/'+f),out+'/.gitignore',out+'/.gitattributes',...fs.readdirSync(tools).map(f=>tools+'/'+f)];
 fs.writeFileSync(out+'/sha256.txt',list.sort().map(f=>hash(f)+'  '+f).join('\n')+'\n',{flag:'wx'});
}
check(out);console.log(out,verify(out+'/sha256.txt'),'hashes verified');
