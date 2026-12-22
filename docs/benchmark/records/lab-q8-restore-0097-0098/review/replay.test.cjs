// Integration checks using both extracted historical packages and original input files.
const test=require('node:test'),assert=require('node:assert/strict');
const path=require('node:path'),fs=require('node:fs');
const root=path.resolve(__dirname,'../../../../..');
const {plan}=require(path.join(root,'tools/qwen4-history-replay.cjs'));
const get=(v,w,...args)=>plan(root,path.join(root,'output/aios-lab-recovered',v),v,w,args);
for(const v of ['0097','0098'])for(const w of ['1','2','4','8']){
  test(v+' x '+w+' uses the original driver, flags, inputs and grouping',()=>{
    const p=get(v,w,'--replay');
    const [driver,set,...tail]=p.args;
    assert(!Object.hasOwn(p.opts,'AIOS_QWEN4_EXE'));
    assert.equal(p.opts.AIOS_CPU_WAVE,w);
    const rows=fs.readFileSync(path.join(root,set.slice(6)),'utf8').trim().split(/\r?\n/).slice(1);
    assert.equal(rows.length,w==='1'?34:32);
    const ids=rows.map(l=>l.split('\t')[0]);
    if(v==='0097'){
      assert.equal(driver,path.join(root,'output/aios-lab-recovered/0097/aios-inference-lab/q8-auto.cjs'));
      assert.deepEqual(tail,[]);
      for(let i=1;i<ids.length;i++)assert.equal(ids[i]===ids[i-1],i%Number(w)!==0);
    }else{
      assert.equal(driver,path.join(root,'tools/qwen4-cpu.cjs'));
      assert.deepEqual(tail,['16','96']);
      assert.equal(new Set(ids).size,rows.length);
      assert.equal(p.opts.AIOS_Q4_THREADS,w==='8'?'12':'10');
      assert.equal(p.opts.AIOS_LAB_COLD_FUSE,w==='8'?'decode':'0');
      assert.deepEqual(get(v,w,'--trace',set),p);
    }
  });
}
test('interactive and custom frames use the regular scheduler',()=>{
  for(const v of ['0097','0098']){
    assert.equal(get(v,'8','--trace'),null);
    assert.equal(get(v,'8','--set=custom.tsv','--limit=12'),null);
    assert.equal(get(v,undefined,'--set=custom.tsv'),null);
  }
});
test('no silent changes to replay wave or output limits',()=>{
  assert.throws(()=>get('0097',undefined,'--replay'));
  assert.throws(()=>get('0097','3','--replay'));
  assert.throws(()=>get('0098','8','--replay','--set=alt.tsv'));
  assert.throws(()=>get('0098','8','--replay','--limit=12'));
});
