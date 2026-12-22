const fs=require('node:fs'),assert=require('node:assert/strict');
const read=file=>fs.readFileSync(__dirname+'/'+file,'utf8').trim().split(/\r?\n/);
const set=read('../../0092-auto.tsv').slice(1).map(l=>l.split('\t'));
assert.deepEqual(read('manual.tsv').slice(1).map(l=>l.split('\t').slice(0,7)),set);
const sum=xs=>xs.reduce((s,x)=>s+x,0);
function val(l,k){const m=l.match(new RegExp('\\b'+k+'=([.0-9]+)'));assert(m,k);return +m[1];}
const pct=(a,p)=>a.slice().sort((x,y)=>x-y)[Math.ceil(a.length*p)-1];
function summary(rows) {
 const tokens=sum(rows.map(w=>w.tokens)),seconds=sum(rows.map(w=>w.seconds));
 return {tokens,seconds,tps:tokens/seconds,allTps:(tokens+sum(rows.map(w=>w.n)))/sum(rows.map(w=>w.last)),
  medianFirstMs:1000*pct(rows.map(w=>w.first),.5),gapP95ms:pct(rows.flatMap(w=>w.gaps),.95)};
}
const evidence={},runs={};
let reference,config;
for(const tag of process.argv.slice(2)){
 const lines=read(tag+'.txt'),head=JSON.parse(lines[0]),end=JSON.parse(lines.at(-1));
 const get=k=>lines.filter(l=>l.startsWith(k+'='));
 assert.equal(end.status,0);assert.equal(end.tag,tag);
 const pins=tag==='on'||tag==='off',smoke=pins||tag==='switch';
 const widths=pins?[1,2]:smoke?[1,1,2,2,1]:[1,2,4,8,1,1,2,4,8,1];
 assert.equal(get('preload_ready pid').length,1);
 assert.equal(get('waves').length,1);
 assert.match(get('waves')[0],/wfmt=Q8 .*cap=96 residual=false prefix=16 .*mtp=true kv=fp32 .*depth=auto joint=true/);
 assert.equal(val(get('hot_k')[0],'hot_k'),39);
 assert.match(get('dense_calls')[0],/overlap=true/);
 const req=get('request'),done=get('done'),waves=get('wave'),phase=get('phase'),policy=get('schedule');
 for(const arr of [waves,phase,policy])assert.equal(arr.length,widths.length);
 assert.equal(req.length,sum(widths));assert.equal(done.length,req.length);
 const ids=done.map((l,i)=>{
  const tokens=JSON.parse(l.split(' tokens=')[1]),stop=l.match(/stop=(\w+)/)[1];
  assert.equal(val(l,'done'),i);assert.equal(val(req[i],'request'),i);
  assert.equal(val(l,'output'),tokens.length);
  assert.equal(val(req[i],'limit'),smoke?4:+set[i][3]);
  assert(stop==='limit'?tokens.length===val(req[i],'limit'):stop==='eos'&&[248044,248046].includes(tokens.at(-1)));
  return {tokens,stop};
 });
 let offset=0;
 const rows=widths.map((n,i)=>{
  const w=waves[i],p=policy[i],f=phase[i];
  assert.equal(val(w,'wave'),i);assert.equal(val(p,'schedule'),i);assert.equal(val(f,'phase'),i);
  assert.equal(val(w,'lanes'),n);assert.equal(val(p,'lanes'),n);
  const wide=smoke?i===1||(!pins&&i===2):n===8;
  const cold=pins?(tag==='on'?'All':'Off'):wide?'Decode':'Off';
  const expected=pins?(tag==='on'?11:9):wide?12:10;
  const mode=smoke?['Latency','Throughput','Auto','Auto','Auto'][i]:tag.startsWith('auto')?'Auto':wide?'Throughput':'Latency';
  assert(p.includes('policy='+mode+' ')&&p.includes('cold='+cold+' '));
  assert(p.includes('pinned_threads='+pins+' pinned_cold='+pins));
  assert.equal(val(p,'threads'),expected);
  assert.equal(val(p,'wide_at'),tag==='switch'&&i===2?2:8);
  assert.equal(val(f,'pre_fuse'),cold==='All'?val(f,'pre_miss'):0);
  assert.equal(val(f,'gen_fuse'),cold==='Off'?0:val(f,'gen_miss'));
  if(cold!=='Off')assert(val(f,'gen_fuse')>0);
  const tokens=sum(ids.slice(offset,offset+n).map(x=>x.tokens.length-1));
  offset+=n;
  assert.equal(tokens,val(w,'decoded'));
  const first=val(w,'first'),last=val(w,'last');
  const gaps=Array.from(w.matchAll(/\(([\d.]+), \d+, \d+, \d+\)/g),m=>+m[1]).slice(1);
  return {n,tokens,first,last,seconds:last-first,gaps};
 });
 if(!smoke) {
  const invariant={...head.hashes};
  delete invariant[head.args[1].slice(6)];
  // The live input timer changed after ABBA. Both launchers use the same
  // offline --set path. Validate their distinct hashes before pooling.
  const frontend='aios-inference-lab/q8-auto.cjs';
  const used=/[12]$/.test(tag)?__dirname+'/initial.cjs':frontend;
  assert.equal(invariant[frontend],require('node:crypto').createHash('sha256').update(fs.readFileSync(used)).digest('hex'));
  delete invariant[frontend];
  config??={invariant,req,opts:head.opts};assert.deepEqual({invariant,req,opts:head.opts},config);
  reference??=ids;assert.deepEqual(ids,reference);
  runs[tag]=rows;
 }else if(reference){
  ids.forEach((r,i)=>assert.deepEqual(r.tokens,reference[i].tokens.slice(0,4)));
 }
 const gpu=read(tag+'.csv').map(l=>+l.split(',')[2]).filter(Number.isFinite);
 evidence[tag]={pid:val(get('preload_ready pid')[0],'pid'),wall:end.wall,peakMiB:Math.max(...gpu),
   rssMiB:Math.max(...get('peak_bytes').map(l=>val(l,'rss_bytes')))/1048576,
   widths,threads:policy.map(p=>val(p,'threads')),fused:phase.map(l=>val(l,'gen_fuse')),
   ...(!smoke?{overall:summary(rows),byWidth:Object.fromEntries([1,2,4,8].map(n=>[n,summary(rows.filter(w=>w.n===n))]))}:{})};
}
for(const mode of ['manual','auto']){
 const rows=Object.entries(runs).filter(([k])=>k.startsWith(mode)).flatMap(([,v])=>v);
 if(rows.length)evidence[mode]={overall:summary(rows),byWidth:Object.fromEntries([1,2,4,8].map(n=>[n,summary(rows.filter(w=>w.n===n))]))};
}
console.log(JSON.stringify(evidence,(_,n)=>typeof n==='number'?+n.toFixed(4):n,2));
