// Same set, reversed order. Keep first results and compare all eight outputs.
const fs=require('node:fs'),assert=require('node:assert/strict'),{execFileSync}=require('node:child_process');
const dir=__dirname+'/';
const original=JSON.parse(fs.readFileSync(dir+'round4.json','utf8'));
const tags=original.map(r=>r.tag);
const next=['q8-k42ls96-mixed-layer3','q8-k42s96-mixed-off3','q8-k42s96-mixed-off4','q8-k42ls96-mixed-layer4'];
for(const tag of next){
  execFileSync(process.execPath,[dir+'run.cjs',tag],{stdio:'inherit'});
  tags.push(tag);
  const all=JSON.parse(execFileSync(process.execPath,[dir+'check.cjs',...tags],{encoding:'utf8',maxBuffer:4<<20}));
  assert.deepEqual(all.slice(0,4),original);
  const r=all.at(-1),base=original[tag.includes('layer')?1:0];
  const cfg=t=>JSON.parse(fs.readFileSync(dir+t+'.txt','utf8').split('\n')[0]);
  assert.deepEqual(cfg(tag),cfg(base.tag));
  assert.deepEqual(r.limits,base.limits);
  assert.ok(r.peak>0);
  for(const [i,row] of r.rows.entries()){
    for(const k of ['id','gen','limit','pre_miss','gen_miss','pre_hits','gen_hits'])
      assert.equal(row[k],base.rows[i][k]);
  }
  fs.writeFileSync(dir+'round'+tags.length+'.json',JSON.stringify(all,null,2)+'\n',{flag:'wx'});
  console.log({tag,decode:r.decode,gen:r.gen,misses:r.misses});
}
