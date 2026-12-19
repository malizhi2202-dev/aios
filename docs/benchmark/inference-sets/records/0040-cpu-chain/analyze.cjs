const fs=require('node:fs'),assert=require('node:assert/strict');
const lines=p=>fs.readFileSync(__dirname+'/'+p,'utf8').trim().split(/\r?\n/);
const fields=l=>Object.fromEntries([...l.matchAll(/(\w+)=([^ ]+)/g)].map(([,k,v])=>[k,Number.isNaN(+v)?v:+v]));
const sum=a=>a.reduce((x,y)=>x+y,0), avg=a=>sum(a)/a.length;
const pct=(a,f)=>a.slice().sort((x,y)=>x-y)[Math.ceil(a.length*f)-1];
function read(name,width,tsv='w'+width+'.tsv'){
 const joint=true;
 const mode=name.split('-').at(-1);
 const src=lines(tsv).slice(1).map(l=>l.split('\t'));
 const log=lines(name+'-'+width+'.txt'),h=fields(log.shift());
 const rows=[],waves=[];
 assert.equal(h.prefix,0);assert.equal(h.weights,'All');assert.equal(h.waves,width);
 for(const key of ['joint','mtp'])assert.equal(h[key],String(joint));
 assert.equal(h.residual,String(!name.includes('q8')));
 assert.equal(h.threads,8);assert.equal(h.cap,88);assert.equal(h.kv,'fp32');assert.equal(h.direct,'true');
 let b,answer;
 for(const l of log){
  const r=fields(l);
  if(l.startsWith('request=')){
    const [,id,,limit,style,scene,prompt]=src[rows.length];
    assert.equal(r.request,+id);assert.equal(r.limit,+limit);
    rows.push({id:+id,limit:+limit,style,scene,prompt,ids:JSON.parse(l.split('ids=')[1])});
  }else if(l.startsWith('wave=')){
    const times=JSON.parse(l.split('times=')[1].replaceAll('(','[').replaceAll(')',']'));
    assert.equal(r.wave,waves.length);assert.equal(r.lanes,width);
    assert.equal(times[0][1],width);assert.equal(times[0][2]??0,0);
    assert(Math.abs(sum(times.map(t=>t[0]))/1000-r.last)<1e-6);
    assert.equal(sum(times.slice(1).map(([,n,,a=0])=>n+a)),r.decoded);
    if(joint){
      assert.equal(r.depth,['both','depth'].includes(mode)?4:1);
      assert.equal(r.cache,String(['both','cache'].includes(mode)));
      r.proposed=r.proposed.split(',').map(Number);
      r.kept=r.kept.split(',').map(Number);
      assert.equal(sum(r.proposed),r.attempted);
      assert.equal(sum(r.kept),r.accepted);
      assert.equal(r.proposed.length,4);
      for(let k=0;k<4;k++){
         assert(r.kept[k]<=r.proposed[k]);
         if(k>=r.depth)assert.equal(r.proposed[k],0);
         if(k>0)assert(r.kept[k]<=r.kept[k-1]&&r.proposed[k]<=r.proposed[k-1]);
      }
      assert.equal(sum(times.map(t=>t[2])),r.attempted);
      assert.equal(sum(times.map(t=>t[3])),r.accepted);
      assert(r.ready<=r.queued && r.accepted<=r.attempted && r.attempted<=r.scored);
      assert(times.every(([,n,p,a])=>a<=p && p<=n*r.depth && n+p<=16 && n<=width));
    }
    b={...r,times,count:0};waves.push(b);
  }else if(l.startsWith('projections=')||l.startsWith('peak_bytes=')){
    Object.assign(b,r);
  }else if(l.startsWith('done=')){
    const row=rows[b.wave*width+b.count++];
    assert.equal(row.id,r.done);assert.equal(row.ids.length,r.input);
    const tokens=JSON.parse(l.split('tokens=')[1]);assert.equal(tokens.length,r.output);
    assert.equal(r.stop,[248044,248046].includes(tokens.at(-1))?'eos':'limit');
    if(r.stop==='limit')assert.equal(r.output,row.limit);
    assert(r.output<=row.limit && r.output>0);
    assert.equal(r.ttft,b.first);
    answer=Object.assign(row,{tokens,stop:r.stop,elapsed:r.total,ttft:r.ttft});
  }else if(l.startsWith('{')){
    answer.text=JSON.parse(l).text;answer=null;
  }else throw Error(l);
 }
 assert.equal(rows.length,src.length);assert.equal(waves.length*width,rows.length);
 assert(rows.every(v=>typeof v.text==='string'));
 for(const w of waves){
    const batch=rows.slice(width*w.wave,width*(w.wave+1));
    assert.equal(w.count,width);assert(w.peak_bytes>0);
    assert.equal(sum(batch.map(r=>r.tokens.length-1)),w.decoded);
    if(joint){
      assert.equal(w.queued,w.diff_loads);
      assert(w.diff_waits<=w.queued && w.diff_wait_ns>=0);
      assert(w.cache==='true'||w.retained===0);
      const positions=sum(batch.map(r=>r.ids.length))+sum(w.times.slice(1).map(([,n,p])=>n+p));
      assert.equal(w.jobs+w.shared,positions*320);
      assert.equal(w.projections,positions*20);
      assert.equal(w.decisions,w.projections*8);
      assert.equal(w.tiles+w.tile_reuse,positions*8*(10*16+30*32));
    }
    let time=0;
    for(const [ms,n] of w.times){
      assert.equal(n,batch.filter(r=>r.elapsed>time+1e-6).length);
      time+=ms/1000;
    }
 }
 const total=k=>sum(waves.map(w=>w[k]??0));
 const sec=total('last')-total('first'),decoded=total('decoded');
 const full=waves.flatMap(w=>w.times.slice(1).filter(t=>t[1]===width));
 const perf={name,width,decoded,sec,tps:decoded/sec,fullRounds:full.length,
    fullTps:1000*sum(full.map(([,n,,a=0])=>n+a))/sum(full.map(t=>t[0])),
    avgLane:avg(rows.filter(v=>v.tokens.length>1).map(v=>(v.tokens.length-1)/(v.elapsed-v.ttft))),
    e2e:(decoded+rows.length)/total('last'),ttft:pct(rows.map(v=>v.ttft),.5),p95:pct(rows.map(v=>v.elapsed),.95),
    peak:Math.max(...waves.map(w=>w.peak_bytes))/2**30,cpuSec:waves.at(-1).cpu_ms/1000,limits:rows.filter(v=>v.stop==='limit').length,
    ...Object.fromEntries('misses shared jobs tiles tile_reuse queued ready scored attempted accepted draft_ms wait_ms moe_ms diff_wait_ns diff_waits retained diff_bytes'.split(' ').map(k=>[k,total(k)]))};
 perf.byDepth=[0,1,2,3].map(k=>[sum(waves.map(b=>b.proposed[k])),sum(waves.map(b=>b.kept[k]))]);
 perf.gap95=pct(waves.flatMap(b=>b.times.slice(1).map(t=>t[0])),.95);
 return {perf,rows,waves};
}
function compare(a,b){
 const diffs=[];
 for(const [i,x] of a.rows.entries()){
    const y=b.rows[i];
    assert.deepEqual(x.ids,y.ids);assert.equal(x.id,y.id);assert.equal(x.limit,y.limit);
    if(x.stop!==y.stop||x.text!==y.text||JSON.stringify(x.tokens)!==JSON.stringify(y.tokens))diffs.push(x.id);
 }
 return diffs;
}
if(require.main===module){
 const reports=[];
 for(const w of [1,2,4,8]){
    const base=read('base',w),joint=read('both',w);
    reports.push({width:w,base,joint,diffs:compare(base,joint),ratio:joint.perf.tps/base.perf.tps});
 }
 console.log(JSON.stringify(reports,null,2));
}
module.exports={read,compare};
