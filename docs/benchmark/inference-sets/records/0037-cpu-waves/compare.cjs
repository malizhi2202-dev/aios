// Validate request separation across widths and deduplicate quality counts.
const fs=require('node:fs'), assert=require('node:assert/strict');
const read=n=>JSON.parse(fs.readFileSync(__dirname+'/'+n+'.json','utf8'));
const same=(a,b)=>a.stop===b.stop && JSON.stringify(a.tokens)===JSON.stringify(b.tokens);
const widths=[1,2,4,8], all={};
const mismatches={};
for(const mode of ['q8','mix']){
  const first=read(mode+'-1');
  for(const prefix of [...widths.map(n=>mode+'-'+n),'repeat-'+mode+'-1']){
    const {rows,summary:s}=read(prefix);
    all[prefix]=s;
    mismatches[prefix]=[];
    for(const [i,row] of rows.entries()){
      const ref=first.rows[i];
      assert.deepEqual(row.ids,ref.ids);
      assert.equal(row.limit,ref.limit);
      if(!same(row,ref)) mismatches[prefix].push(i);
    }
    if(mode==='mix'){
      assert(s.decisions===s.projections*8 && s.high>0 && s.high<s.decisions);
      assert(s.loads>0 && s.loads<=s.high);
      if(s.width>1) assert(s.grouped>0);
    }
    if(s.width>1)assert(s.fullRounds>0 && s.decodeShared>0);
  }
}
const paired=(baseline,candidate)=>{
  const a=read(baseline).rows,b=read(candidate).rows;
  return a.map((x,i)=>{
    const y=b[i];
    assert.deepEqual(x.ids,y.ids);
    return {id:x.id,prompt:x.prompt,expected:x.expected,identical:same(x,y),
      q8:x.text,mixed:y.text,q8stop:x.stop,mixedStop:y.stop,q8Strict:x.strict,mixedStrict:y.strict};
  });
};
const quality=paired('q8-1','mix-1'),old=paired('old-q8-8','old-mix-8');
const differences={
  same:quality.filter(x=>x.identical).map(x=>x.id),
  lost:quality.filter(x=>x.q8Strict&&!x.mixedStrict).map(x=>x.id),
  gained:quality.filter(x=>!x.q8Strict&&x.mixedStrict).map(x=>x.id)
};
const compare=widths.map(w=>{
 const a=all['q8-'+w], b=all['mix-'+w];
 return {width:w,aggregatePct:(b.aggregate/a.aggregate-1)*100,peakChangeGiB:b.peakGiB-a.peakGiB,
   fullPct:(b.fullRate/a.fullRate-1)*100,overallPct:(b.endToEnd/a.endToEnd-1)*100};
});
console.log(JSON.stringify({compare,all,mismatches,differences,quality,old},null,2));
