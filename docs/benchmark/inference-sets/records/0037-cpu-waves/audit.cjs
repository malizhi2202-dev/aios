// Recompute batch and per-request metrics from raw logs. No assumed occupancy.
const fs=require('node:fs'),assert=require('node:assert/strict');
const cases=require('./set.cjs');
const read=f=>fs.readFileSync(__dirname+'/'+f,'utf8').trim();
const sum=a=>a.reduce((s,v)=>s+v,0);
const quant=(a,f)=>a.slice().sort((a,b)=>a-b)[Math.ceil(f*a.length)-1];
const fields=line=>Object.fromEntries(Array.from(line.matchAll(/(\w+)=([^ ]+)/g),([,k,v])=>[k,isNaN(+v)?v:+v]));
const close=(a,b)=>assert(Math.abs(a-b)<0.00001,a+' != '+b);
const file=process.argv[2];
const regression=file.startsWith('old-')||file.startsWith('full-');
const [,mode,num]=file.match(/(q8|mix)-(\d+)$/),width=+num;
const tsv=read(regression?file.split('-')[0]+'.tsv':'../../0037-wave37.tsv').split(/\r?\n/).slice(1).map(l=>l.split('\t'));
const lines=read(file+'.txt').split(/\r?\n/);
const header=fields(lines.shift());
assert.equal(header.waves,width);
assert.equal(header.threads,8);
assert.equal(header.cap,88);
assert.equal(header.residual,String(mode==='mix'));
assert.equal(header.direct,'true');
assert.equal(header.mtp,'false');
assert.equal(header.kv,'fp32');
const rows=[],groups=[];
let group,answer;
for(const line of lines){
 const f=fields(line);
 if(line.startsWith('request=')){
  const i=rows.length,[,id,,lim,style,scene,prompt]=tsv[i];
  assert.equal(+id,f.request);
  assert.equal(+lim,f.limit);
  if(!regression)assert.equal(prompt,cases[i][1]);
  const ids=JSON.parse(line.split('ids=')[1]);
  rows.push({id:+id,limit:+lim,ids,prompt,scene,style});
 }else if(line.startsWith('wave=')){
  assert.equal(f.wave,groups.length);
  assert.equal(f.lanes,width);
  assert.equal(rows.length,(groups.length+1)*width);
  const times=JSON.parse(line.split('times=')[1].replaceAll('(','[').replaceAll(')',']'));
  assert.equal(times[0][1],width);
  assert.equal(sum(times.slice(1).map(x=>x[1])),f.decoded);
  close(times[0][0]/1000,f.first);
  close(sum(times.map(x=>x[0]))/1000,f.last);
  group={...f,times,done:0};
  groups.push(group);
 }else if(line.startsWith('peak_bytes=')||line.startsWith('projections=')){
  Object.assign(group,f);
 }else if(line.startsWith('done=')){
  const r=rows[group.wave*width+group.done++];
  const tokens=JSON.parse(line.split('tokens=')[1]);
  assert.equal(f.done,r.id);assert.equal(f.output,tokens.length);
  assert.equal(f.input,r.ids.length); assert(f.output<=r.limit);
  assert.equal(f.stop,[248044,248046].includes(tokens.at(-1))?'eos':'limit');
  if(f.stop==='limit')assert.equal(f.output,r.limit);
  close(f.total,sum(group.times.slice(0,f.output).map(x=>x[0]))/1000);
  close(f.ttft,group.first);
  Object.assign(r,{tokens,first:f.ttft,total:f.total,stop:f.stop,output:f.output});
  answer=r;
 }else if(line.startsWith('{')){
  const text=JSON.parse(line).text.replace(/<\|(?:im_end|endoftext)\|>$/,'').trim();
  answer.text=text;
  if(!regression&&answer.style==='check'){
   answer.expected=cases[answer.id][2];
   answer.strict=text===answer.expected;
  }
  answer=null;
 }else throw Error(line);
}
assert.equal(rows.length,tsv.length);
assert.equal(groups.length*width,tsv.length);
assert(rows.every(r=>typeof r.text==='string'));
for(const g of groups){
 const chunk=rows.slice(g.wave*width,(g.wave+1)*width);
 assert.equal(g.done,width);assert(g.peak_bytes>0);
 assert.deepEqual(g.times.map(x=>x[1]),Array.from({length:Math.max(...chunk.map(r=>r.output))},(_,i)=>chunk.filter(r=>r.output>i).length));
 const positions=sum(chunk.map(r=>r.ids.length-header.prefix+r.output-1))+(g.wave===0?header.prefix:0);
 assert(g.shared>=g.decode_shared&&g.shared<=positions*320);
 if(width===1)assert.equal(g.shared,0);
 if(mode==='mix'){
  assert.equal(g.projections,20*positions);
  assert.equal(g.decisions,8*g.projections);
  assert(g.diff_loads<=g.corrected&&g.corrected<=g.decisions);
  assert.equal(g.diff_bytes,g.diff_loads*221184);
  assert(g.mixed_reuse<=g.shared);
 }
}
const total=k=>sum(groups.map(g=>g[k]??0));
const slots=groups.flatMap(g=>g.times.slice(1));
const full=slots.filter(s=>s[1]===width);
const decodeSec=total('last')-total('first');
const decoded=total('decoded');
const out=sum(rows.map(r=>r.output));
assert.equal(decoded,out-rows.length);
const summary={width,mode,requests:rows.length,outputs:out,decodeSec,decoded,
  aggregate:decoded/decodeSec,perSlot:decoded/decodeSec/width,
  perActiveLane:decoded/sum(rows.map(r=>r.total-r.first)),
  activeMean:sum(slots.map(([ms,k])=>ms*k))/1000/decodeSec,
  fullRounds:full.length,fullRate:full.length*width*1000/sum(full.map(x=>x[0])),
  endToEnd:out/total('last'),wallSec:total('last'),medianFirst:quant(rows.map(r=>r.first),0.5),
  firstCold:groups[0].first,p95gap:quant(slots.flatMap(([ms,n])=>Array(n).fill(ms)),0.95),
  peakGiB:Math.max(...groups.map(g=>g.peak_bytes))/2**30,cpuMs:groups.at(-1).cpu_ms,
  strict:rows.filter(r=>r.strict).length,limits:rows.filter(r=>r.stop==='limit').length,
  shared:total('shared'),decodeShared:total('decode_shared'),decodeReusePct:100*total('decode_shared')/decoded/320,
  grouped:total('mixed_reuse'),projections:total('projections'),decisions:total('decisions'),high:total('corrected'),loads:total('diff_loads'),diffMiB:total('diff_bytes')/2**20};
console.log(JSON.stringify({summary,header,rows,groups},null,2));
