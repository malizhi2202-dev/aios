const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync}=require('node:child_process');
const d=__dirname+'/',read=f=>fs.readFileSync(d+f,'utf8').trimEnd().split(/\r?\n/);
const mode=process.argv[2],check=process.argv.includes('--check');
const old=read('../0085-q8-kv/b0.txt'),cfg=JSON.parse(old[0]);
const prefix='../0068-q8-cold/quick.tsv';
const cases=mode==='fixed'?['base','direct','page','reuse','depth','full']:['a1','b1','b2','a2'];
const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
const val=(s,k)=>Number(s.match(new RegExp('\\b'+k+'=([.\\d]+)'))[1]);
const sum=a=>a.reduce((x,y)=>x+y,0);
const data=read(mode+'.tsv').slice(1).map(l=>l.split('\t'));
assert.equal(data.length,mode==='fixed'?8:32);
const outputs=lines=>lines.filter(l=>l.startsWith('done=')).map(l=>({i:val(l,'done'),stop:l.match(/stop=(\w+)/)[1],ids:JSON.parse(l.split(' tokens=')[1])}));
const gold=outputs(old);
const report=[],diffs=[];
let ref;
for(const tag of cases){
 const all=tag==='full'||/^b\d/.test(tag),flag=t=>all||tag===t?'1':'0';
 const opts={...cfg.opts,AIOS_CPU_WAVE:'2',AIOS_LAB_KV_DIRECT:flag('direct'),AIOS_LAB_KV_PAGES:flag('page'),
 AIOS_LAB_REUSE_ROWS:flag('reuse'),AIOS_CPU_WAVE_DEPTH:flag('depth')==='1'?'8':'auto',
 AIOS_LAB_HOT_PROFILE:'docs/benchmark/inference-sets/records/0066-q8-hot/routes.tsv'};
 const args=[cfg.args[0],'--set=docs/benchmark/inference-sets/records/0086-q8-share/'+mode+'.tsv','16','96'];
 const log=tag+'.txt';
 if(!check&&!process.argv.includes('--skip-'+tag)){
  const fd=fs.openSync(d+log,'wx');fs.writeSync(fd,JSON.stringify({opts,args})+'\n');
  const start=performance.now();
  const r=spawnSync(process.execPath,args,{env:{...env,...opts},stdio:['ignore',fd,fd],windowsHide:true});
  fs.writeSync(fd,JSON.stringify({status:r.status,wall:(performance.now()-start)/1000})+'\n');fs.closeSync(fd);
 }
 const lines=read(log), pick=k=>lines.filter(l=>l.startsWith(k+'='));
 assert.equal(JSON.parse(lines.at(-1)).status,0);
 assert.deepEqual(JSON.parse(lines[0]),{opts,args});
 assert.match(pick('waves')[0],/waves=2 weights=All wfmt=Q8 threads=10 cap=96 residual=false prefix=16 .*mtp=true kv=fp16 .*joint=true/);
 assert.equal(val(pick('hot_k')[0],'hot_k'),42);
 assert.ok(val(pick('hot_batches')[0],'hot_vectors')>0);
 const page=pick('kv_direct')[0];
 assert.ok(page.includes('kv_direct='+(flag('direct')==='1')+' kv_pages='+(flag('page')==='1')));
 const pages=val(page,'sealed_pages');assert.equal(pages>0,flag('page')==='1');
 const out=outputs(lines),req=pick('request'),waves=pick('wave'),saved=pick('reuse_wave');
 assert.equal(out.length,data.length);assert.equal(req.length,out.length);
 assert.equal(waves.length*2,out.length);assert.equal(saved.length,waves.length);
 for(const [i,r] of out.entries()){
  assert.equal(r.i,i);assert.equal(val(req[i],'limit'),+data[i][3]);
  assert.ok(r.stop==='limit'?r.ids.length===+data[i][3]:r.stop==='eos'&&[248044,248046].includes(r.ids.at(-1)));
 }
 if(!ref)ref={out,req};assert.deepEqual(req,ref.req);
 const compare=(x,y,against)=>{
  if(JSON.stringify(x)===JSON.stringify(y))return;
  let at=0;while(at<x.ids.length&&x.ids[at]===y.ids[at])at++;
  diffs.push({tag,against,i:x.i,at,got:x.ids[at],expected:y.ids[at],stop:x.stop,other:y.stop});
 };
 out.forEach((r,i)=>compare(r,ref.out[i],'baseline'));
 if(mode==='fixed'){
   for(let i=0;i<4;i++)compare(out[i],gold[i],'0085');
   compare(out[5],{...out[4],i:5},'same prompt');
 }
 const field=(key,a=waves)=>sum(a.map(l=>val(l,key)));
 const deep=key=>Array.from({length:4},(_,j)=>sum(saved.map(l=>JSON.parse(l.split(key+'=')[1].split(']')[0]+']')[j])));
 const cpu=field('cpu_saved',saved),gpu=field('gpu_saved',saved);
 if(mode==='fixed'||flag('reuse')==='0')assert.equal(cpu>0&&gpu>0,flag('reuse')==='1');
 const seconds=field('last')-field('first'),gen=field('decoded');
 assert.equal(gen,sum(out.map(r=>r.ids.length-1)));
 const metrics={tag,gen,seconds,speed:gen/seconds,full:(gen+out.length)/field('last'),first:field('first')/waves.length,
 pages,cpu,gpu,deep:deep('extra5_8'),kept:deep('kept5_8'),attempted:field('attempted'),accepted:field('accepted'),
 kvMs:field('kv',pick('core').filter(l=>l.includes('stage=gen')))/gen/1e6,
 peak:Math.max(...pick('peak_bytes').map(l=>val(l,'peak_bytes')))/2**20,
 gpuVectors:val(pick('hot_batches')[0],'hot_vectors'),diffs:diffs.filter(v=>v.tag===tag)};
 report.push(metrics);console.log(JSON.stringify(metrics));
}
const file=mode+'.json';
if(check)assert.deepEqual(JSON.parse(read(file).join('\n')),{report,diffs});
else fs.writeFileSync(d+file,JSON.stringify({report,diffs},null,2)+'\n',{flag:'wx'});
assert.deepEqual(diffs,[]);
