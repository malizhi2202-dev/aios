// Compare the same concurrent requests with identical prefix policy.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const lines=file=>fs.readFileSync(__dirname+'/'+file,'utf8').trim().split(/\r?\n/);
const fields=line=>Object.fromEntries(Array.from(line.matchAll(/(\w+)=([^ ]+)/g),([,k,v])=>[k,isNaN(+v)?v:+v]));
const sum=x=>x.reduce((a,b)=>a+b,0);
const pct=(x,f)=>x.slice().sort((a,b)=>a-b)[Math.ceil(x.length*f)-1];
function read(mode,width){
  const tsv=lines('w'+width+'.tsv').slice(1).map(l=>l.split('\t'));
  const log=lines((process.env.REVERSE==='1'?'reverse-':'')+mode+'-'+width+'.txt');
  const header=fields(log.shift());
  assert.equal(header.prefix,0);
  assert.equal(header.weights.toLowerCase(),mode);
  assert.equal(header.residual,'false');
  assert.equal(header.mtp,'false');
  assert.equal(header.direct,'true');
  assert.equal(header.kv,'fp32');
  assert.equal(header.threads,8);
  assert.equal(header.cap,88);
  assert.equal(header.waves,width);
  const rows=[],batches=[];let batch,answer;
  for(const line of log){
    const r=fields(line);
    if(line.startsWith('request=')){
      const [,id,,limit,style,scene,prompt]=tsv[rows.length];
      assert.equal(+id,r.request);
      assert.equal(+limit,r.limit);
      rows.push({id:+id,limit:+limit,style,scene,prompt,ids:JSON.parse(line.split('ids=')[1])});
    }else if(line.startsWith('wave=')){
      assert.equal(r.lanes,width);
      assert.equal(r.wave,batches.length);
      const times=JSON.parse(line.split('times=')[1].replaceAll('(','[').replaceAll(')',']'));
      assert.equal(times[0][1],width);
      const extra=sum(times.slice(1).map(x=>x[1]-1));
      assert.equal(r.dense_reuse,mode==='off'?0:extra*40);
      assert.equal(r.head_reuse,mode==='all'?extra:0);
      if(mode==='off')assert.equal(r.shared,0);
      assert(r.decode_shared<=r.shared);
      assert(Math.abs(sum(times.map(t=>t[0]))/1000-r.last)<1e-6);
      assert.equal(sum(times.slice(1).map(t=>t[1])),r.decoded);
      batch={...r,times,count:0};
      batches.push(batch);
    }else if(line.startsWith('peak_bytes=')){
      assert(r.peak_bytes>0); Object.assign(batch,r);
    }else if(line.startsWith('done=')){
      const row=rows[batch.wave*width+batch.count++];
      assert.equal(row.id,r.done);
      assert.equal(row.ids.length,r.input);
      const tokens=JSON.parse(line.split('tokens=')[1]);
      assert.equal(tokens.length,r.output);
      assert.equal(r.stop,[248044,248046].includes(tokens.at(-1))?'eos':'limit');
      if(r.stop==='limit')assert.equal(r.output,row.limit);
      assert(r.output<=row.limit);
      assert(Math.abs(r.ttft-batch.first)<1e-6);
      assert(Math.abs(r.total-sum(batch.times.slice(0,tokens.length).map(t=>t[0]))/1000)<1e-6);
      answer=Object.assign(row,{tokens,stop:r.stop,elapsed:r.total,ttft:r.ttft});
    }else if(line.startsWith('{')){
      answer.text=JSON.parse(line).text;answer=null;
    }else throw Error(line);
  }
  assert.equal(rows.length,tsv.length);
  assert.equal(rows.length,batches.length*width);
  assert(rows.every(r=>typeof r.text==='string'));
  for(const b of batches){
    const slice=rows.slice(b.wave*width,(b.wave+1)*width);
    assert.equal(b.count,width);
    for(const [i,[ms,n]] of b.times.entries()){
      assert(ms>0);
      assert.equal(n,slice.filter(r=>r.tokens.length>i).length);
    }
  }
  const total=k=>sum(batches.map(b=>b[k]));
  const decoded=total('decoded'),sec=total('last')-total('first');
  const output=sum(rows.map(r=>r.tokens.length));
  assert.equal(output-rows.length,decoded);
  const gaps=batches.flatMap(b=>b.times.slice(1).flatMap(([ms,n])=>Array(n).fill(ms)));
  const full=batches.flatMap(b=>b.times.slice(1).filter(t=>t[1]===width));
  const summary={mode,width,output,decoded,sec,tps:decoded/sec,
    fullRounds:full.length,fullTps:1000*width*full.length/sum(full.map(t=>t[0])),
    cpuMs:batches.at(-1).cpu_ms,wallSec:total('last'),endToEnd:output/total('last'),
    first:pct(rows.map(r=>r.ttft),0.5),p95gap:pct(gaps,0.95),
    peakGiB:Math.max(...batches.map(b=>b.peak_bytes))/2**30,
    moeMs:total('decode_moe_ms')/decoded,headMs:total('decode_head_ms')/decoded,waitMs:total('decode_wait_ms')/decoded,
    routed:total('decode_shared'),routedPct:100*total('decode_shared')/decoded/320,
    dense:total('dense_reuse'),head:total('head_reuse'),misses:total('misses')};
  if(mode!=='off')assert(summary.routed>0);
  return {header,summary,batches,rows};
}
const widths=process.argv.slice(2).map(Number);
const output=[];
for(const width of widths.length?widths:[2,4,8]){
  const runs=['off','ffn','all'].map(m=>read(m,width));
  const [base,ffn,all]=runs.map(a=>a.summary);
  const mismatch=[];
  for(const [i,r] of runs[0].rows.entries()){
    for(const run of runs.slice(1)){
      const other=run.rows[i];
      assert.deepEqual(r.ids,other.ids);
      if(r.stop!==other.stop || JSON.stringify(r.tokens)!==JSON.stringify(other.tokens)){
        mismatch.push([r.id,run.summary.mode]);
      }
    }
  }
  const change=(a,b)=>100*(b.tps/a.tps-1);
  output.push({width,mismatch,ffnPct:change(base,ffn),headPct:change(ffn,all),bothPct:change(base,all),runs});
}
console.log(JSON.stringify(output,null,2));
