const fs=require('node:fs'),assert=require('node:assert/strict');
const read=f=>fs.readFileSync(__dirname+'/'+f,'utf8').trim().split(/\r?\n/);
const sum=a=>a.reduce((x,y)=>x+y,0),round=n=>+n.toFixed(4);
const pct=(a,p)=>a.slice().sort((a,b)=>a-b)[Math.ceil(p*a.length)-1];
function val(line,k){const m=line.match(new RegExp('\\b'+k+'=([.\\d]+)'));assert(m,k);return +m[1]}
let ref;
const results={},answers=require('../0087-iq3/answers.json');
for(const tag of process.argv.slice(2)){
 const lines=read(tag+'.txt'),get=k=>lines.filter(l=>l.startsWith(k+'='));
 const cfg=JSON.parse(lines[0]),end=JSON.parse(lines.at(-1)),w=get('wave'),p=get('phase');
 assert.equal(end.status,0);assert.equal(end.tag,tag);
 assert.match(get('waves')[0],/wfmt=Q8 threads=10 cap=96 residual=false prefix=16 .*mtp=true kv=fp32 .*joint=true/);
 const ids=get('done').map((line,i)=>{
  const tokens=JSON.parse(line.split(' tokens=')[1]),stop=line.match(/stop=(\w+)/)[1];
  assert.equal(val(line,'done'),i);assert.equal(val(line,'output'),tokens.length);
  assert(stop==='limit'?tokens.length===val(get('request')[i],'limit'):stop==='eos'&&[248044,248046].includes(tokens.at(-1)));
  return {tokens,stop};
 });
 const req=get('request');assert.equal(ids.length,req.length);
 const multi=val(get('waves')[0],'waves')>1;
 const invariant={...cfg,opts:{...cfg.opts},req};
 const room=/^speed[ap][34]$|^(long|multi|fixed)[ap]\d+$/.test(tag);
 const expectedK=room?(/a\d+$/.test(tag)?42:39):34;
 assert.equal(+cfg.opts.AIOS_LAB_HOT_K,expectedK);
 assert.equal(val(get('hot_k')[0],'hot_k'),expectedK);
 if(room)delete invariant.opts.AIOS_LAB_HOT_K;
 const mode=tag.match(/([ahdpgz])\d+$/)[1];
 const dense='dpz'.includes(mode),asyncMode='pz'.includes(mode),global='gz'.includes(mode);
 assert.equal(cfg.opts.AIOS_LAB_Q8_DENSE,dense?'1':'0');
 assert.equal(cfg.opts.AIOS_LAB_Q8_ASYNC,asyncMode?'1':'0');
 assert.equal(cfg.opts.AIOS_LAB_Q8_CHAIN,'hz'.includes(mode)?'1':'0');
 assert.equal(cfg.opts.AIOS_LAB_Q8_GLOBAL,global?'1':'0');
 assert.equal(val(get('dx12_mode')[0],'matrices'),dense?41:1);
 assert.equal(get('dense_calls').length,+dense);
 assert.equal(get('global_steps').length,+global);
 if(dense)assert(get('dense_calls')[0].includes('overlap='+asyncMode+' '));
 assert.equal(cfg.opts.AIOS_DX_VERIFY,/^(quick|wide)/.test(tag)?'1':'0');
 assert(get('q8_chain')[0].startsWith('q8_chain='+'hz'.includes(mode)+' '));
 for(const k of ['CHAIN','DENSE','ASYNC','GLOBAL'])delete invariant.opts['AIOS_LAB_Q8_'+k];
 if(ref)assert.deepEqual(ref.invariant,invariant);else ref={ids,invariant};
 const diff=ids.flatMap((r,i)=>JSON.stringify(r)===JSON.stringify(ref.ids[i])?[]:[i]);
 const q=get('q8_chain')[0],hot=get('hot_batches')[0],calls=val(get('hot_dispatches')[0],'hot_dispatches');
 const verify=cfg.opts.AIOS_DX_VERIFY==='1',chain=cfg.opts.AIOS_LAB_Q8_CHAIN==='1';
 assert.equal(calls,val(hot,'hot_batches')*(chain?(verify?3:1):2));
 if(verify&&chain)assert.equal(val(q,'compared'),val(hot,'hot_vectors')*2048);
 if(get('global_gpu_slots').length){
  assert.equal(sum(JSON.parse(get('global_gpu_slots')[0].split('=')[1])),40*val(get('hot_k')[0],'hot_k'));
  assert.equal(sum(JSON.parse(get('cpu_limits')[0].split('=')[1].split(' peak')[0])),3840);
 }
 const gen=sum(w.map(l=>val(l,'decoded'))),sec=sum(w.map(l=>val(l,'last')-val(l,'first')));
 const steps=w.flatMap(l=>Array.from(l.matchAll(/\(([\d.]+), (\d+), (\d+), (\d+)\)/g),m=>m.slice(1).map(Number)).slice(1));
 assert.equal(gen,sum(steps.map(x=>x[1]+x[3])));
 assert.equal(gen,sum(ids.map(x=>x.tokens.length-1)));
 const sub=k=>round(sum(p.map(l=>val(l,k)))/gen);
 const csv=read(tag+'.csv').map(l=>l.split(',').map(Number)).filter(a=>a.length===5&&a[2]>0);
 const text=lines.filter(l=>l.startsWith('{"text":')).map(l=>JSON.parse(l).text.replace(/<\|(?:im_end|endoftext)\|>$/,'').trim());
 assert.equal(text.length,ids.length);
 const info={gen,sec:round(sec),tps:round(gen/sec),e2e:round((gen+ids.length)/sum(w.map(l=>val(l,'last')))),
  firstMs:round(val(w[0],'first')*1000),medianFirstMs:round(1000*pct(w.map(l=>val(l,'first')),0.5)),
  p95StepMs:round(pct(steps.map(x=>x[0]),0.95)),gpuMiB:Math.max(...csv.map(x=>x[2])),
  rssMiB:round(Math.max(...get('peak_bytes').map(l=>val(l,'rss_bytes')))/1048576),
  wall:round(end.wall),calls,diff};
 if(!multi){
  info.byLimit={};
  for(const limit of new Set(req.map(l=>val(l,'limit')))){
   const v=w.filter((_,i)=>val(req[i],'limit')===limit);
   info.byLimit[limit]=round(sum(v.map(l=>val(l,'decoded')))/sum(v.map(l=>val(l,'last')-val(l,'first'))));
  }
  info.draft={steps:steps.length,attempted:sum(steps.map(x=>x[2])),accepted:sum(steps.map(x=>x[3])),perStep:round(gen/steps.length),msPerToken:round(sec*1000/gen)};
 }
 if(p.length){assert.equal(p.length,w.length); info.phase=Object.fromEntries(['gen_miss','gen_wait','gen_hot','gen_moe','gen_draft'].map(k=>[k,sub(k)]));}
 if(tag.startsWith('fixed'))info.wrong=text.flatMap((s,i)=>s===answers[i]?[]:[i]);
 info.changedText=diff.map(i=>[i,text[i]]);
 results[tag]=info;
}
console.log(JSON.stringify(results,null,2));
