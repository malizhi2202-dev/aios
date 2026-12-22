const fs=require('node:fs'),assert=require('node:assert/strict');
const old='../../../records/lab-iq3-02/';
const answers=require('../0087-iq3/answers.json');
function load(tag){
 const lines=fs.readFileSync(__dirname+'/'+tag+'.txt','utf8').trim().split(/\r?\n/);
 const cfg=JSON.parse(lines[0]);
 assert.equal(JSON.parse(lines.at(-1)).status,0);
 const output=lines.filter(l=>l.startsWith('{"text":')).map(l=>JSON.parse(l).text.replace(/<\|(?:im_end|endoftext)\|>$/,'').trim());
 const rows=lines.filter(l=>l.startsWith('done=')).map((l,i)=>{
  assert.equal(+l.match(/^done=(\d+)/)[1],i);
  return {i,ids:JSON.parse(l.split(' tokens=')[1]),stop:l.match(/stop=(\w+)/)[1],text:output[i],ok:answers[i]===output[i]};
 });
 assert.equal(rows.length,32);
 if(cfg.opts.AIOS_LAB_GSQ_CHAIN==='1'){
  const g=lines.find(l=>l.startsWith('gsq_gpu_vectors='));
  const v=JSON.parse(g.split('=')[1].split(' gsq_checked')[0]);
  assert.deepEqual(v.flatMap((n,i)=>n?[i]:[]),[7,13,37]);
  assert.equal(+g.split('gsq_checked=')[1],v.reduce((x,y)=>x+y)*3072);
  console.log(tag,g,lines.find(l=>l.startsWith('gsq_chain=')));
 }
 return {rows,req:lines.filter(l=>l.startsWith('request='))};
}
const base=load(old+'oldgpu13');
for(const tag of process.argv.slice(2)){
 const r=load(tag);assert.deepEqual(r.req,base.req);
 const changes=r.rows.flatMap((x,i)=>JSON.stringify(x)===JSON.stringify(base.rows[i])?[]:[{i,old:base.rows[i],now:x}]);
 const failed=r.rows.filter(x=>!x.ok).map(x=>x.i);
 console.log(JSON.stringify({tag,failed,changes}));
 if(tag==='abase')assert.deepEqual(changes,[]);
}

