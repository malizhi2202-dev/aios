// Reproduce the buffered joint schedule. The selected hits are removed first,
// then misses acquire buffers, then the hit group precedes misses at the MRU end.
const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const dir=__dirname+'/';
const read=p=>fs.readFileSync(dir+p,'utf8');
const raw=fs.readFileSync(dir+'routes2.bin');
const trace=read('q8-k42s96-mixed-trace2.txt');
const ref=read('../0075-q8-hits/q8-k42s96-mixed-off1.txt');
const outputs=s=>s.split(/\r?\n/).filter(l=>/^(request|done)=/.test(l)).map(l=>l.replace(/ ttft=\S+ total=\S+ /,' '));
assert.equal(outputs(ref).length,64);assert.deepEqual(outputs(trace),outputs(ref));
assert.equal(+trace.match(/^stage_trace_bytes=(\d+)/m)[1],raw.length);
assert.equal(raw.subarray(0,4).toString(),'Q8T2');
const initial=[],original=fs.readFileSync(dir+'routes.bin');
let oldPos=4;
const rows=JSON.parse(read('../0075-q8-hits/round1.json'))[0].rows;
const measured=trace.split(/\r?\n/).filter(l=>l.startsWith('moe='));
assert.equal(measured.length,64);
const events=[];
let pos=4;
for(const r of rows){
 for(const [phase,label] of ['pre','gen'].entries()){
   const line=measured[r.id*2+phase];
   assert.ok(line.startsWith('moe='+r.id+' stage='+label+' '));
   const field=k=>+line.match(new RegExp(' '+k+'=(\\d+)'))[1];
   assert.equal(field('layers'),r[label+'_layers']);
   assert.equal(field('hits'),r[label+'_hits']);
   assert.equal(field('cold'),r[label+'_miss']);
   for(let i=0;i<r[label+'_layers'];i++){
     if(events.length<40){
       const count=raw[pos++];
       const ids=Array.from(raw.subarray(pos,pos+count));
       assert.equal(ids.length,count);assert(count<=96);assert.equal(new Set(ids).size,count);
       initial.push(ids);pos+=count;
     }
     const begin=pos;
     const p=raw[pos++],layer=raw[pos++],n=raw[pos++];
     assert.equal(layer,i%40);assert.equal(p,phase);
     const ids=[],counts=[];
     for(let j=0;j<n;j++){
       ids.push(raw[pos++]);counts.push(raw[pos++]);
       assert(counts[j]>=1&&counts[j]<=16);
     }
     assert.equal(new Set(ids).size,ids.length);
     assert(raw.subarray(begin,pos).equals(original.subarray(oldPos,oldPos+pos-begin)));
     oldPos+=pos-begin;
     events.push({id:r.id,phase,layer,ids,counts});
   }
 }
}
assert.equal(pos,raw.length);
assert.equal(oldPos,original.length);
function profile(end){
 const hist=Array.from({length:80},()=>Array(256).fill(0));
 for(const e of events)if(e.id<end)e.ids.forEach((x,j)=>hist[40*e.phase+e.layer][x]+=e.counts[j]);
 return hist;
}
const rank=hist=>hist.map(a=>a.map((_,i)=>i).filter(i=>a[i]>0).sort((u,v)=>a[v]-a[u]||u-v));
const train=rank(profile(16));
function replay(order,pre,gen,check=false){
 const keep=order.map((ids,i)=>new Set(ids.slice(0,i<40?pre:gen)));
 const cache=initial.map(row=>row.slice());
 const results=rows.map(r=>({id:r.id,pre:0,gen:0,preHit:0,genHit:0}));
 for(const {id,phase,layer,ids} of events){
   const a=cache[layer],hit=[],miss=[],protectedIds=keep[40*phase+layer];
   for(const x of ids){
     const k=a.indexOf(x);
     if(k<0)miss.push(x);else {a.splice(k,1);hit.push(x)}
   }
   const k=phase?'gen':'pre';
   results[id][k]+=miss.length;results[id][k+'Hit']+=hit.length;
   while(a.length && a.length+ids.length>96){
     let last=a.length-1;
     while(last>=0&&protectedIds.has(a[last]))last--;
     a.splice(last<0?a.length-1:last,1);
   }
   a.unshift(...hit,...miss);
   if(a.length>96)a.length=96;
 }
 if(check)for(const r of results)for(const label of ['pre','gen']){
   assert.equal(r[label],rows[r.id][label+'_miss'],'misses '+label+' '+r.id);
   assert.equal(r[label+'Hit'],rows[r.id][label+'_hits'],'hits '+label+' '+r.id);
 }
 const sum=k=>results.slice(16).reduce((s,r)=>s+r[k],0);
 return {pre,gen,preMiss:sum('pre'),genMiss:sum('gen'),score:4*sum('gen')+sum('pre')};
}
const base=replay(train,0,0,true);
const candidates=[];
for(const pre of [0,16,32,48,64])for(const gen of [0,16,32,48,64]){
 assert.ok(train.every((ids,i)=>ids.length>=(i<40?pre:gen)));
 candidates.push(replay(train,pre,gen));
}
candidates.sort((a,b)=>a.score-b.score||(a.pre+a.gen)-(b.pre+b.gen)||a.pre-b.pre);
const selected=candidates.find(c=>(c.pre||c.gen)&&c.preMiss<=1.05*base.preMiss);
assert(selected);
const all=profile(32);
const groups=rank(all).map((ids,i)=>ids.slice(0,i<40?selected.pre:selected.gen));
const files={'protect.tsv':'q8-stage-v1\n'+groups.map((ids,i)=>[Math.floor(i/40),i%40,...ids].join(' ')).join('\n')+'\n'};
for(const [p,label] of ['pre','gen'].entries())
 files[label+'.tsv']=all.slice(40*p,40*(p+1)).map(a=>a.join('\t')).join('\n')+'\n';
const data={calibration:'0075',seedCounts:initial.map(a=>a.length),traceSha256:crypto.createHash('sha256').update(raw).digest('hex'),events:events.length,
  base,selected,beatsLRU:selected.score<base.score,changed:groups.slice(0,40).reduce((n,a,i)=>n+a.filter(x=>!groups[i+40].includes(x)).length,0),candidates};
files['plan.json']=JSON.stringify(data,null,2)+'\n';
for(const [name,content] of Object.entries(files)){
 if(process.argv.includes('--check'))assert.equal(read(name),content);
 else fs.writeFileSync(dir+name,content,{flag:'wx'});
}
console.log(JSON.stringify({base,selected,beatsLRU:data.beatsLRU,events:data.events}));
