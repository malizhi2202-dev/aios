const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const assert=require('node:assert/strict'),cp=require('node:child_process');
for(const id of ['0020','0021']){
 const dir='docs/benchmark/inference-sets/records/'+id+'-cpu-share/';
 const read=name=>fs.readFileSync(dir+name,'utf8').trim();
 const list=read('sha256.txt').split(/\r?\n/);
 for(const line of list){
   const [hash,file]=line.split('  ');
   assert.equal(crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex'),hash,file);
 }
 const second=id==='0021',html=read(second?'report-holdout.html':'report.html');
 assert(!/undefined|NaN/.test(html));
 assert.equal(html.match(/<details id=/g).length,7);
 for(const [,url] of html.matchAll(/href="([^"]+)"/g)){
   if(url.startsWith('#'))assert(html.includes('id="'+url.slice(1)+'"'),url);
   else assert(fs.existsSync(path.resolve(dir,url)),url);
 }
 const run=(name,...args)=>cp.execFileSync(process.execPath,[__dirname+'/'+name+'.cjs',...args],{encoding:'utf8'}).trim();
 const report=run('check',dir,...(second?['--holdout']:[]));
 console.log(id,list.length,'hashes verified.',report.split('\n').at(-1));
 if(!second){console.log(run('meter-check',dir));continue}
 console.log('8 concurrent requests. Mean steps and total step milliseconds per round');
 for(const arm of ['main','dev','pick']){
   const rounds=read('holdout/'+arm+'.log').split(/^END\r?$/m).filter(b=>b.includes('CASE\tset 8 96\t'));
   assert.equal(rounds.length,2);
   const steps=rounds.flatMap(b=>b.split('\n').filter(l=>l.startsWith('STEP')).map(l=>JSON.parse(l.slice(5))));
   const profile=a=>[a.length/rounds.length,Math.round(a.reduce((n,s)=>n+s[7]-s[6],0)/1000/rounds.length)];
   const small=steps.filter(a=>a[1]<=8),wide=steps.filter(a=>a[1]>8);
   console.log(arm,'<=8 positions',profile(small),'>8 positions',profile(wide));
 }
}
