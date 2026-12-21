// Cross-check identical requests under other lane widths. Reference is 2-lane FP16.
const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync}=require('node:child_process');
const d=__dirname+'/',read=f=>fs.readFileSync(d+f,'utf8').trimEnd().split(/\r?\n/);
const {opts,args}=JSON.parse(read('full.txt')[0]);
const check=process.argv.includes('--check');
const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
const take=a=>a.filter(l=>/^(request|done)=/.test(l)).map(l=>l.replace(/ ttft=\S+ total=\S+ /,' '));
const ref=take(read('base.txt'));
assert.equal(ref.length,16);
const seq=a=>[...a].sort();
const summary=[];
for(const width of ['1','4','8']){
 const path='lanes'+width+'.txt',config={...opts,AIOS_CPU_WAVE:width};
 if(!check){
  const fd=fs.openSync(d+path,'wx');
  fs.writeSync(fd,JSON.stringify({opts:config,args})+'\n');
  const r=spawnSync(process.execPath,args,{env:{...env,...config},stdio:['ignore',fd,fd],windowsHide:true});
  fs.writeSync(fd,JSON.stringify({status:r.status})+'\n');fs.closeSync(fd);
 }
 const lines=read(path),match=k=>lines.filter(l=>l.startsWith(k+'='));
 assert.deepEqual(JSON.parse(lines[0]),{opts:config,args});assert.equal(JSON.parse(lines.at(-1)).status,0);
 assert.match(match('waves')[0],new RegExp('^waves='+width+' .*kv=fp16 .*depth=8 joint=true'));
 assert.match(match('kv_direct')[0],/kv_direct=true kv_pages=true sealed_pages=22/);
 assert.equal(match('reuse_wave').length,8/+width);
 assert.match(match('hot_batches')[0],/hot_vectors=[1-9]/);
 const all=seq(take(lines)),gold=seq(ref);
 const diffs=gold.flatMap((l,i)=>l===all[i]?[]:[{ref:l,actual:all[i]}]);
 assert.equal(all.length,gold.length);
 for(const w of match('wave')){
   const times=[...w.matchAll(/\(([\d.]+), (\d+), (\d+), (\d+)\)/g)];
   assert.ok(times.length>0);
   for(const [,ms,n,extra,ok] of times)assert.ok(+n+ +extra<=16 && +ok<=+extra && +extra<=8*n);
 }
 summary.push({width,diffs});
 console.log(width,diffs.length);
}
if(!check)fs.writeFileSync(d+'lanes.json',JSON.stringify(summary,null,2)+'\n',{flag:'wx'});
else assert.deepEqual(summary,JSON.parse(read('lanes.json').join('\n')));
assert.ok(summary.every(v=>!v.diffs.length));
