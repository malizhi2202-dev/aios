// Read-only evidence check. From repo root: node <dir>/audit.cjs <log stem> ...
const fs = require('node:fs'), assert = require('node:assert/strict');
const read = name => fs.readFileSync(__dirname+'/'+name,'utf8').trim().split(/\r?\n/);
const sum = a => a.reduce((x,y)=>x+y,0);
const pct = (a,p=.5) => a.slice().sort((x,y)=>x-y)[Math.ceil(a.length*p)-1];
const val = (l,k) => +l.match(new RegExp('\\b'+k+'=([\\d.]+)'))[1];
const sig = lines => lines.filter(l=>/^(request|done)=/.test(l)).map(l=>l.replace(/ ttft=.* tokens=/,' '));
const fixed = x => +x.toFixed(3);
const groups = {}, runs = {}, all = [];
const src = {layout:'0098-q8-layout/mix',tail:'0099-q8-tail/base',slots:'0100-q8-slots/plan',anchor:'0097-q8-mtp/cpu'};
const tags=process.argv.slice(2);
assert(tags.length && new Set(tags).size === tags.length);
for (const tag of tags) {
  const [,mode,w] = tag.match(/^(base|clean|layout|tail|slots|anchor)([1248])_\d+$/);
  const before = mode==='base', compact = !!src[mode] && mode!=='anchor';
  const raw=read(tag+'.txt'), cfg=JSON.parse(raw[0]), end=JSON.parse(raw.at(-1));
  const get=k=>raw.filter(l=>l.startsWith(k+'='));
  assert.equal(tag,end.tag); assert.equal(end.status,0);
  const width=+w, n=width===1?34:32;
  const ref=read((src[mode]?'../'+src[mode]+w:'base'+w)+'_1.txt');
  assert.deepEqual(sig(raw),sig(ref),tag);
  if(!src[mode]) {
    const config=JSON.parse(ref[0]);
    const settings=c=>({...c.opts,AIOS_QWEN4_EXE:null});
    assert.deepEqual(settings(cfg),settings(config));
    assert.deepEqual(cfg.args,config.args);
    for (const key of ['request=','done=']) {
      const pick=logs=>sig(logs).filter(l=>l.startsWith(key));
      assert.deepEqual(pick(raw),pick(read('base1_1.txt')).slice(0,n));
    }
  }
  const frozen=read((before?'../0100-q8-slots/':'')+'freeze.sha256');
  for(const f of ['aios-lab.exe','aios_dx12.dll']) {
    const line=frozen.find(l=>l.endsWith('\\release\\'+f));
    assert.equal(cfg.hashes['output/aios-lab/release/'+f],line.split(' ')[0].toLowerCase());
  }
  assert.equal(get('done').length,n); assert.equal(get('request').length,n);
  assert.equal(get('wave').length,n/width);
  assert.equal(val(get('waves')[0],'waves'),width);
  const cap=val(get('waves')[0],'cap'), k=val(get('hot_k')[0],'hot_k');
  if(mode!=='anchor') assert.equal(cap,104);
  assert.equal(k,compact?42:39);
  assert.match(get('waves')[0],/wfmt=Q8 .*residual=false .*mtp=true kv=fp32 .*vnni=Q16 .*joint=true/);
  assert.match(get('dx12_mode')[0],/^dx12_mode=head /);
  const blocked=compact && [2,4].includes(width);
  assert.equal(get('q8_stripped').length,blocked?n/width:0);
  assert.equal(get('state_swap').length,compact&&!blocked?n/width:0);
  assert.equal(get('shared_cpu').length,get('state_swap').length);
  assert.equal(get('cpu_limits').length+get('q8_lru_slots').length,0);
  assert(get('step_stats').every(l=>l.includes(' limit=0 ')));
  const done=get('done'), phase=get('phase');
  const waves=get('wave').map((l,i)=>{
    const rows=done.slice(i*width,(i+1)*width);
    const tokens=val(l,'decoded'), sec=val(l,'last')-val(l,'first');
    assert.equal(val(l,'wave'),i); assert.equal(val(l,'lanes'),width);
    assert.equal(tokens,sum(rows.map(t=>val(t,'output')-1)));
    const intervals=Array.from(l.matchAll(/\(([\d.]+), \d+, \d+, \d+\)/g),m=>+m[1]).slice(1);
    return {tokens,sec,width,first:val(l,'first'),wait:val(phase[i],'gen_wait'),miss:val(phase[i],'gen_miss'),
      steps:intervals,lanes:rows.filter(r=>val(r,'output')>1).map(r=>(val(r,'output')-1)/(val(r,'total')-val(r,'ttft')))};
  });
  const gpu=read(tag+'.csv').map(l=>l.split(',').map(Number)).filter(row=>Number.isFinite(row[1]) && row[2]>0);
  const row={tag,n,k,cap,wall_s:fixed(end.wall),input:done.map(l=>val(l,'input')),
    peak_MiB:Math.round(Math.max(...get('peak_bytes').map(l=>val(l,'peak_bytes')))/1048576),
    cpu_pct:fixed(val(get('peak_bytes').at(-1),'cpu_ms')/(end.wall*320)),
    gpu_MiB:gpu.length?Math.max(...gpu.map(a=>a[2])):null,
    gpu_pct:gpu.length?fixed(sum(gpu.map(a=>a[1]))/gpu.length):null,
    blocked:get('q8_stripped').length,swaps:sum(get('state_swap').map(l=>val(l,'saves'))),
    shared:sum(get('shared_cpu').map(l=>val(l,'batches'))),steps:get('step_stats').length};
  runs[tag]={...row,...measure(waves)};
  all.push(row);
  (groups[mode+w]??=[]).push(...waves);
  if(width===1){
    (groups[mode+'Short']??=[]).push(...waves.slice(0,32));
    (groups[mode+'Long']??=[]).push(...waves.slice(32));
  }
}
function measure(waves) {
  const total=k=>sum(waves.map(w=>w[k])),tokens=total('tokens'),secs=total('sec');
  return {tokens,seconds:fixed(secs),rate:fixed(tokens/secs),includingFirst:fixed((tokens+total('width'))/(secs+total('first'))),
    first_p50:fixed(pct(waves.map(w=>w.first))),first_p95:fixed(pct(waves.map(w=>w.first),.95)),
    lane_p50:fixed(pct(waves.flatMap(w=>w.lanes))),step_p95_ms:fixed(pct(waves.flatMap(w=>w.steps),.95)),
    cold_ms_token:fixed(total('wait')/tokens),misses:total('miss')};
}
const totals=Object.fromEntries(Object.entries(groups).map(([k,g])=>[k,measure(g)]));
console.log(JSON.stringify({requests:sum(all.map(r=>r.n)),totals,runs},null,2));
