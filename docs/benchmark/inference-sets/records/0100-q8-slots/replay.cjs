// Historical traces only. Fit on 0099 and score the frozen plan on 0098.
const assert=require('node:assert/strict'),fs=require('node:fs'),crypto=require('node:crypto');
const {parse,replay,allocate}=require('../../../../../aios-inference-lab/q8-slots.cjs');
const read=f=>fs.readFileSync(__dirname+'/'+f,'utf8').trim().split(/\r?\n/);
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
const caps=read('slots.plan')[1].split(' ').map(Number);
assert.equal(caps.length,40);assert.equal(caps.reduce((a,b)=>a+b),4160);
const repeat=cap=>caps.map(()=>cap), sum=a=>a.reduce((x,y)=>x+y,0);
function counts(file){
  const raw=read(file+'.txt'),select=k=>raw.filter(l=>l.startsWith(k+'='));
  const val=(l,k)=>Number(l.match(new RegExp(' '+k+'=(\\d+)'))[1]);
  const moe=select('moe'),phases=select('phase');
  assert.equal(phases.length,16);
  return phases.map((p,i)=>({
    layers:['pre','gen'].map((_,j)=>val(moe[2*i+j],'layers')),
    misses:[val(p,'pre_miss'),val(p,'gen_miss')]
  }));
}
function run(tag){
  const bytes=fs.readFileSync(__dirname+'/'+tag+'.bin'),layers=parse(bytes);
  if(tag==='train')assert.deepEqual(caps,allocate(layers,104));
  const expected=counts(tag),ref=counts('../0099-q8-tail/'+(tag==='train'?'base2_1':'old2_1'));
  function simulate(limits,check){
    const byLayer=layers.map((layer,i)=>{
      const detail=[],r=replay(layer,limits[i],detail);
      return {...r,detail};
    });
    let at=0;
    const waves=expected.map(({layers: n},i)=>{
      assert.deepEqual(n,ref[i].layers);
      const result=n.map((len,phase)=>{
        assert.equal(len%40,0);
        let miss=0,groups=0;
        for(let t=0;t<len/40;t++,at++){
          for(const [l,d] of byLayer.entries()){
            assert.equal(layers[l].rows[at].phase,phase);
            miss+=d.detail[at];groups+=Math.ceil(d.detail[at]/12);
          }
        }
        if(check)assert.equal(miss,check[i].misses[phase],tag+' wave '+i+' stage '+phase);
        return {miss,groups};
      });
      return {pre:result[0].miss,gen:result[1].miss,preGroups:result[0].groups,genGroups:result[1].groups};
    });
    assert.equal(at,layers[0].rows.length);
    const totals=Object.fromEntries(Object.keys(waves[0]).map(k=>[k,sum(waves.map(w=>w[k]))]));
    return {totals,waves};
  }
  const original=simulate(repeat(96),expected),base=simulate(repeat(104),ref),plan=simulate(caps);
  const delta=plan.waves.map((r,i)=>r.gen-base.waves[i].gen);
  console.log(tag,base.totals,plan.totals,delta);
  return {sha256:sha(bytes),events:layers[0].rows.length*40,seeds:layers.map(l=>l.seed.length),original,base,plan,delta};
}
const result={caps,train:run('train'),test:run('test')};
fs.writeFileSync(__dirname+'/replay.json',JSON.stringify(result,null,2)+'\n',{flag:'wx'});
