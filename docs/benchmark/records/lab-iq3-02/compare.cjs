const fs=require('node:fs'),assert=require('node:assert/strict');
const root='docs/benchmark/inference-sets/records/0087-iq3/',expected=require('../../../benchmark/inference-sets/records/0087-iq3/answers.json');
function load(file){
 const lines=fs.readFileSync(file,'utf8').trim().split(/\r?\n/);
 assert.equal(JSON.parse(lines.at(-1)).status,0);
 const config=JSON.parse(lines[0]);
 const get=k=>lines.filter(s=>s.startsWith(k+'='));
 const text=lines.filter(l=>l.startsWith('{"text":')).map(l=>JSON.parse(l).text.replace(/<\|(?:im_end|endoftext)\|>$/,'').trim());
 const rows=get('done').map((s,i)=>{
  assert.equal(+s.match(/^done=(\d+)/)[1],i);
  const stop=s.match(/stop=(\w+)/)[1],ids=JSON.parse(s.split(' tokens=')[1]);
  assert(stop==='limit'?ids.length===16:stop==='eos'&&[248044,248046].includes(ids.at(-1)));
  return {i,text:text[i],ok:text[i]===expected[i],ids,stop};
 });
 assert.equal(rows.length,32);assert.equal(text.length,32);
 const layers=config.opts.AIOS_LAB_GSQ_LAYERS?.split(',').map(Number)||[];
 if(layers.length){
  assert.equal(get('gsq_layer').length,layers.length);
  const gpu=config.opts.AIOS_LAB_GSQ_GPU==='1';
  for(const i of layers){
   const line=get('gsq_layer').find(l=>l.startsWith('gsq_layer='+i+' '));
   assert.equal(+line.match(/expert_calls=(\d+)/)[1]>0,!gpu);
  }
  if(gpu){
   const [line]=get('gsq_gpu_vectors');
   const v=JSON.parse(line.split('=')[1].split(' gsq_checked')[0]);
   assert.deepEqual(v.flatMap((n,i)=>n?[i]:[]),layers);
   assert.equal(+line.split('gsq_checked=')[1],v.reduce((a,b)=>a+b,0)*3072);
  }
 }
 return {rows,req:get('request'),config};
}
const prev=load(root+'base.txt'),base=load(__dirname+'/oldbase.txt');
assert.deepEqual(base.rows,prev.rows);assert.deepEqual(base.req,prev.req);
const out={};
for(const tag of process.argv.slice(2)){
 const r=load(__dirname+'/'+tag+'.txt');
 assert.deepEqual(r.req,base.req);
 const failed=r.rows.filter(x=>!x.ok).map(x=>x.i);
 const changes=r.rows.filter((x,i)=>JSON.stringify(x)!==JSON.stringify(base.rows[i])).map(x=>({i:x.i,base:base.rows[x.i],now:x}));
 const regressions=failed.filter(i=>base.rows[i].ok);
 const fixes=r.rows.filter((x,i)=>x.ok&&!base.rows[i].ok).map(x=>x.i);
 out[tag]={failed,regressions,fixes,changes};
 console.log(tag,JSON.stringify(out[tag]));
 if(tag.includes('gpu')){
  const cpu=load(__dirname+'/'+tag.replace('gpu','cpu')+'.txt');
  assert.deepEqual(r.rows,cpu.rows);
  assert.deepEqual(r.config.hashes,cpu.config.hashes);
 }
}

