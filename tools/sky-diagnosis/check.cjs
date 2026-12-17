// Recompute the fixed-question CPU regression from the original report rows.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const dir = process.argv[2] || 'docs/benchmark/records/sky-five-20261217';
const read = file => fs.readFileSync(file, 'utf8');
const median = xs => {
  const a = xs.slice().sort((a, b) => a - b);
  assert(a.length);
  return (a[(a.length-1)>>1] + a[a.length>>1])/2;
};
const round = n => +n.toFixed(3);
const fixed = 'docs/benchmark/records/sky-replay-20261217/historical-cpu.log';
const rows = txt => txt.split(/\r?\n/).filter(s => s.startsWith('ROW\tcpu\t')).map(s => s.split('\t'));
const ref = rows(read(fixed));
assert.equal(ref.length, 64);
const groups = new Map();
function check(file, name, full, threads=12, pin=true, env=false) {
  const txt = read(file);
  for (const value of ['exit=0', 'prefetch=3 blocks=0 wait_ms=0',
      'cpu_threads='+threads+' small_batch_cap=8 caller_pinned='+pin,
      'repacked_isa=avx512vnni cpu_forecast=3', 'repacked_bytes: 2545867520', 'gpu_rows: 0']) {
    assert(txt.includes(value), file+' missing '+value);
  }
  if (env) {
    const config = txt.match(/^ENV (.+)$/m)[1];
    assert.equal(config.includes('AIOS_CPU_AVX2_ONLY='), name==='zero');
    assert.equal(config.includes('AIOS_CPU_NO_PIN='), name==='zero');
    if (name==='zero') assert(config.includes('AIOS_CPU_AVX2_ONLY=0') && config.includes('AIOS_CPU_NO_PIN=0'));
    if (['adaptive','base'].includes(name)) assert(config.includes('HEAD_MODE='+name));
    if (name==='adaptive') assert(/^TRACE\t1\t0\t\d+\t[1-9]\d*\t/m.test(txt));
  }
  const items = rows(txt);
  assert.equal(items.length, full ? 64 : 8, file);
  const group = groups.get(name) || [];
  groups.set(name,group);
  for (const [i,r] of items.entries()) {
    const original = ref[i];
    for (const k of [1,2,3,4,6,8,11,13,14]) assert.equal(r[k],original[k],file+' row '+i+' field '+k);
    if (name!=='adaptive') for (const k of [7,9,10]) assert.equal(r[k], original[k],file+' row '+i+' work '+k);
    const ts=JSON.parse(r[12]), ids=JSON.parse(r[11]);
    assert.equal(ts.length,ids.length);
    assert(ts[0]>0 && ts.at(-1)<=+r[5]);
    const gaps = ts.slice(1).map((t,j)=>t-ts[j]);
    assert(gaps.every(delta=>delta>=0));
    if (+r[3] && +r[2]===1) {
      group.push({q:+r[4], tps:ids.length*1e6/r[5], decode:(ids.length-1)*1e6/(ts.at(-1)-ts[0]),
        first:ts[0]/1e3, fw:+r[9],accepted:+r[10],gaps:gaps.filter(x=>x>2000)});
    }
  }
  if (full) {
    const times = [1,2,4,8].map(n => {
      const batches = [1,2,3].map(k => items.filter(r=>+r[2]===n && +r[3]===k && (n!==1 || +r[4]===0)));
      for (const b of batches) assert(b.length===n && b.every(r=>r[5]===b[0][5]));
      return round(median(batches.map(b=>b.reduce((s,r)=>s+JSON.parse(r[11]).length,0)*1e6/b[0][5])));
    });
    console.log(name, '64/64 match, aggregate 1/2/4/8',times.join(' '));
  }
}
check(fixed,'history',true);
const order = ['auto','zero','main','base','adaptive','adaptive','base','main','zero','auto','full'];
for (const [i,name] of order.entries()) {
  const file=path.join(dir,String(i).padStart(2,'0')+'-'+name+'.log');
  if(process.argv.includes('--partial') && !fs.existsSync(file)) break;
  check(file,name,name==='full',12,true,true);
}
const extra=path.join(dir,'controls');
if(fs.existsSync(extra)){
  for(const name of fs.readdirSync(extra).filter(n=>n.endsWith('.log')).sort()){
    const aff = name.startsWith('aff-');
    const key = aff ? name.slice(6,14) : name.startsWith('host-') ? 'host' : name.slice(2,-4);
    check(path.join(extra,name),key,false,aff||key==='8p'?8:12,!aff&&key!=='12u');
  }
}
const serial=path.join(dir,'serial-cpu.log');
if(fs.existsSync(serial)){
  check(serial,'serial',true);
  for(const mode of ['packed','tensor']){
    const get=prefix=>read(path.join(dir,prefix+'-'+mode+'.log')).split(/\r?\n/)
      .filter(l=>l.startsWith('ROW\t'+mode+'\t')).map(l=>l.split('\t'));
    const prev=get('history'), now=get('serial');
    assert.equal(prev.length,64);
    assert.equal(now.length,64);
    for(const [i,r] of now.entries()){
      for(const k of [1,2,3,4,6,7,8,9,10,11,13,14]) assert.equal(r[k],prev[i][k],mode+' row '+i+' field '+k);
    }
    const sky=rr=>round(median(rr.filter(r=>+r[2]===1 && +r[3] && +r[4]===0).map(r=>JSON.parse(r[11]).length*1e6/r[5])));
    console.log(mode,'64/64 match, sky',sky(prev),sky(now));
  }
}
console.log('tag  n  sky  decode  ttftMs  gapOver2msMedian  fwd  accepted  abstract  skyTrials');
for(const [name,all] of groups){
  const s=all.filter(r=>!r.q), a=all.filter(r=>r.q);
  const m=k=>round(median(s.map(r=>r[k])));
  console.log(name,s.length,m('tps'),m('decode'),m('first'),round(median(s.flatMap(r=>r.gaps))/1e3),m('fw'),m('accepted'),
    round(median(a.map(r=>r.tps))),s.map(r=>round(r.tps)).join('/'));
}
