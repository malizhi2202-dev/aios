// Summarize a completed single-stream qwen4-cpu run, validating every step.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const [set,log] = process.argv.slice(2);
const questions = fs.readFileSync(set,'utf8').trim().split(/\r?\n/).slice(1).map(line=>line.split('\t'));
const lines = fs.readFileSync(log,'utf8').trim().split(/\r?\n/);
const fields = s=>Object.fromEntries(Array.from(s.matchAll(/(\w+)=([^ ]+)/g),([,k,v])=>[k,isNaN(+v)?v:+v]));
const sum = items=>items.reduce((x,y)=>x+y,0);
const quantile = (items,f)=>items.slice().sort((a,b)=>a-b)[Math.ceil(items.length*f)-1];
const rows=[];
let current, elapsed, expertBytes=3342336, hybrid=false, channelMode='off';
for(const line of lines) {
  if(line.startsWith('loaded_ms=')) {
    const header=fields(line);
    hybrid=header.hybrid==='true';
    channelMode=header.channel_mode??'off';
    assert(['off','fixed','guided'].includes(channelMode));
    if(channelMode!=='off') assert(header.columns==='false' && !hybrid);
    if(hybrid)assert.equal(header.columns,'true');
    if (header.columns!==undefined || header.expert_bytes!==undefined) {
      assert(['true','false'].includes(header.columns));
      assert.equal(header.expert_bytes,channelMode!=='off'?3170304:header.columns==='true'?3407872:3342336);
      expertBytes=header.expert_bytes;
    }
    continue;
  }
  if(line.startsWith('request=')){
    assert(!current);
    const {request,limit}=fields(line);
    const [batch,id,workspace,max,style,scene,prompt]=questions[rows.length];
    assert.equal(request,+id);
    assert.equal(limit,+max);
    current={id,style,scene,prompt,batch,workspace,limit,ids:JSON.parse(line.split('ids=')[1]),steps:[]};
  }else if(line.startsWith('pos=')){
    const s=fields(line);
    assert.equal(s.pos,current.steps.length);
    // A verified chain is released together. Charge the full wall time to
    // the first ID, and never count a rejected draft as a second output.
    const prev=current.steps.at(-1);
    const pending=prev?.accepted??prev?.remaining??0;
    assert.equal(s.bonus??0,Number(pending>0));
    if(s.attempted) assert(s.pos>=current.ids.length && s.pos+s.attempted<current.ids.length+Number(current.limit)-1);
    if (s.cached) {
      assert.equal(s.cached,1);
      assert(s.pos<current.ids.length-1 && !s.bonus && s.ms===0 && s.next===0);
    } else if (s.bonus) {
      assert.equal(s.ms,0);
      s.remaining=pending-1;
    } else {
      assert([0,1,2,3,4].includes(s.attempted??0) && [0,1,2,3,4].includes(s.accepted??0));
      assert((s.accepted??0)<=(s.attempted??0));
      assert((s.guide_correct??0)<=(s.guide_used??0) && (s.guide_used??0)<=(s.guide_hit??0));
      assert((s.guide_correct??0)<=(s.accepted??0) && (s.guide_used??0)<=(s.attempted??0));
      if (s.shared_later!==undefined) {
        assert([0,1].includes(s.depth_stop) && [0,1].includes(s.late_stop));
        assert(s.depth_stop+s.late_stop<=1);
        if (s.depth_stop || s.late_stop) assert(s.attempted>=1+s.late_stop && s.attempted<4);
        assert(s.shared_later>=0 && s.shared_later<=s.shared);
        assert(s.shared_later<=320*Math.max(0,s.attempted-1));
        assert(s.shared<=320*s.attempted);
      }
      assert(s.ms>0 && s.misses>=0 && s.misses<=320*(1+(s.attempted??0)) && s.moe_ms<=s.ms+0.01);
      if(hybrid){
        for(const n of [s.row_calls,s.col_calls,s.row_reads,s.col_reads])assert(Number.isInteger(n)&&n>=0);
        assert.equal(s.row_reads+s.col_reads,s.misses+s.guesses-s.correct);
        assert.equal(s.row_calls+s.col_calls+s.shared,320*(1+s.attempted));
      }
    }
    current.steps.push(s);
  }else if(line.startsWith('peak_bytes=')||line.startsWith('tuner_keys=')){
    Object.assign(current,fields(line));
  }else if(line.startsWith('switch_q4=')){
    assert(channelMode!=='off' && current.switch_q4===undefined);
    const {switch_q4:lo,switch_q8:hi}=fields(line);
    assert([lo,hi].every(n=>Number.isSafeInteger(n)&&n>=0));
    assert(channelMode!=='fixed'||lo===0);
    const positions=sum(current.steps.filter(s=>!s.bonus&&!s.cached).map(s=>1+(s.attempted??0)));
    assert.equal(lo+hi,320*positions);
    Object.assign(current,{switch_q4:lo,switch_q8:hi});
  }else if(line.startsWith('done=')){
    if(channelMode!=='off') assert(current.switch_q4!==undefined);
    const r=fields(line);
    const output=JSON.parse(line.split('tokens=')[1]);
    assert.equal(r.done,+current.id);
    assert.equal(current.ids.length,r.input);
    assert.equal(output.length,r.output);
    assert.equal(current.steps.length,r.input+r.output-1);
    assert(!current.steps.at(-1).accepted && !current.steps.at(-1).remaining);
    assert.deepEqual(current.steps.slice(r.input-1).map(s=>s.next),output);
    assert.equal(r.stop,[248044,248046].includes(output.at(-1))?'eos':'limit');
    assert(r.output<=current.limit && (r.stop==='eos'||r.output===current.limit));
    assert(Math.abs(r.decode_tps-(r.output-1)/(r.total-r.ttft))<0.001);
    assert(current.peak_bytes>0);
    Object.assign(current,r,{tokens:output});
  }else if(line.startsWith('{')){
    current.text=JSON.parse(line).text;
    assert(current.stop);
    rows.push(current);
    current=null;
  }else if(line.startsWith('elapsed=')){
    elapsed=parseFloat(line.slice(8));
  }else throw Error(line);
}
assert(!current && elapsed>0 && rows.length===questions.length);
function report(group){
  const steps=group.flatMap(r=>r.steps.slice(r.input));
  const dt=sum(group.map(r=>r.total-r.ttft));
  const ms=steps.map(s=>s.ms);
  const calls=steps.filter(s=>!s.bonus);
  const attempts=sum(calls.map(s=>s.attempted??0));
  const accepted=steps.length-calls.length;
  const evaluations=calls.length+attempts;
  const misses=sum(calls.map(s=>s.misses))/steps.length;
  const hasPrefetch=steps.length && steps[0].guesses!==undefined;
  const metric=k=>sum(calls.map(s=>s[k]))/steps.length;
  const speculative=hasPrefetch ? metric('guesses')-metric('correct') : 0;
  if(hasPrefetch) for (const s of calls) {
    assert(s.correct<=s.guesses && s.correct<=s.misses && s.wait_ms>=0);
  }
  return {
    ...(channelMode==='off'?{}:{channelMode,switch_q4:sum(group.map(r=>r.switch_q4)),switch_q8:sum(group.map(r=>r.switch_q8))}),
    requests:group.length, input:sum(group.map(r=>r.input)), output:sum(group.map(r=>r.output)),
    cached_prompt_positions:sum(group.map(r=>r.steps.filter(s=>s.cached).length)),
    guide_proposals:sum(calls.map(s=>s.guide_hit??0)),
    guide_verified:sum(calls.map(s=>s.guide_used??0)),
    guide_accepted:sum(calls.map(s=>s.guide_correct??0)),
    ...(calls.some(s=>s.policy && s.policy!=='Fixed')?{policies:Object.fromEntries([...new Set(calls.map(s=>s.policy))].map(mode=>{
      const p=calls.filter(s=>s.policy===mode);
      return [mode,{calls:p.length,confirmed:sum(p.map(s=>1+s.accepted)),two_drafts:p.filter(s=>s.attempted===2).length,
        accepted_two:p.filter(s=>s.accepted===2).length,partial:p.filter(s=>s.attempted===2&&s.accepted===1).length,
        shared:sum(p.map(s=>s.shared)),ms:sum(p.map(s=>s.ms))}];
    }))}:{}),
    ...(calls.some(s=>s.probing!==undefined)?{
      eligible:calls.filter(s=>s.policy!=='Fixed').length,
      probes:sum(calls.map(s=>s.probing)),lookahead:sum(calls.map(s=>s.lookahead)),
      depth_stops:sum(calls.map(s=>s.depth_stop??0)),late_stops:sum(calls.map(s=>s.late_stop??0)),
      shared_later:sum(calls.map(s=>s.shared_later??0)),
      chains:[1,2,3,4].map(depth=>{
        const attempts=calls.filter(s=>s.attempted===depth);
        return {depth,calls:attempts.length,full:attempts.filter(s=>s.accepted===depth).length,
          partial:attempts.filter(s=>s.accepted>0&&s.accepted<depth).length,
          rejected:attempts.filter(s=>s.accepted===0).length};
      })
    }:{}),
    eos:group.filter(r=>r.stop==='eos').length, decode_steps:steps.length, decode_seconds:dt,
    decode_tps:steps.length/dt, min_tps:Math.min(...group.map(r=>r.decode_tps)),
    max_tps:Math.max(...group.map(r=>r.decode_tps)),
    median_ttft_s:quantile(group.map(r=>r.ttft),0.5), p95_ttft_s:quantile(group.map(r=>r.ttft),0.95),
    per_token_ms:dt*1000/steps.length, p50_ms:quantile(ms,0.5), p95_ms:quantile(ms,0.95),
    mean_moe_ms:metric('moe_ms'), mean_head_ms:metric('head_ms'),
    mean_layer_max_reads_ms:metric('slow_reads_ms'),
    mean_expert_misses:misses, expert_hit_pct:100*(1-misses*steps.length/(320*evaluations)),
    ...(calls.some(s=>s.draft_ms>0) ? {attempts,accepted,rejected:attempts-accepted,
      skipped:calls.filter(s=>!s.attempted).length,mean_draft_ms_per_output:metric('draft_ms'),
      target_positions:evaluations} : {}),
    ...(hybrid?{layouts:Object.fromEntries(['row_calls','col_calls','row_reads','col_reads'].map(k=>[k,sum(calls.map(s=>s[k]))]))}:{}),
    expert_read_mib_per_token:(hybrid?metric('row_reads')*3342336+metric('col_reads')*3407872:
      (misses+speculative)*expertBytes)/(1<<20),
    ...(hasPrefetch ? {mean_wait_ms:metric('wait_ms'),mean_predict_ms:metric('predict_ms'),
      mean_dispatch_ms:metric('dispatch_ms'),mean_guesses:metric('guesses'),
      mean_correct:metric('correct'),mean_unused:speculative} : {})
  };
}
console.log(JSON.stringify({elapsed,peak_bytes:Math.max(...rows.map(r=>r.peak_bytes)),
  cpu_ms:rows.at(-1).cpu_ms,all:report(rows),
  by_style:Object.fromEntries([...new Set(rows.map(r=>r.style))].map(s=>[s,report(rows.filter(r=>r.style===s))])),
  requests:rows.map(({steps,ids,tokens,...rest})=>rest)
},(_,v)=>typeof v==='number'?+v.toFixed(5):v,2));
