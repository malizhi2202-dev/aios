'use strict';
// Offline verification never invokes the model, a compiler, or the stored
// executable. Restore writes only missing files under a source-derived path.
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),{gunzipSync}=require('node:zlib');
const {createHash}=require('node:crypto');
const {layout,inspect}=require('../aios-inference-lab/gpu-first-v2/q4-accelerated/build.cjs');
const {evaluate}=require('./qwen4-v2-targets.cjs');
const folder='0318-v2-q4-sustained-assist',home='docs/benchmark/inference-sets/records/'+folder+'/';
const exe='381f4d228a269c5aa0d103c51339d786b1d087dacc6dc281de10ef24bb050880';
const sha=data=>createHash('sha256').update(data).digest('hex');
const hashes={
 'bindings.json':'cb1a9a100010db1c76c3640b3eb858c8a87f7fddffaefad6047d671cb366f904',
 'round.json':'d808e81a7791e4b4020089cecc3e5f2fc50f3226d4afa7d55afa59a53f85b4c2',
 'results.json':'9633b3628f8011d9abef78cc776cac57d9f853cf4fca896707d244bad9d1e0b1',
 'runtime.json.gz':'c4074582f89aaa0b14c7a59d8a10d0dc830a505b1a8e0deb8d095570351ff8d7'
};
const read=name=>fs.readFileSync(home+name);
function verify(){
 for(const [name,digest] of Object.entries(hashes))assert.equal(sha(read(name)),digest,name);
 const manifest=JSON.parse(read('bindings.json')),plan=layout();
 assert.deepEqual(manifest.inputs,plan.inputs,'Wrong 0318 sources');
 assert.equal(manifest.program,exe);assert.equal(manifest.kernels.length,107);
 const programs=JSON.parse(read('programs.json')),round=JSON.parse(read('round.json'));
 assert.equal(programs['output/aios-lab-0318-q4/aios-v2.exe'],exe);
 const routes='docs/benchmark/inference-sets/records/0066-q8-hot/routes.tsv';
 assert.equal(sha(fs.readFileSync(routes)),round.hashes[routes]);
 const packed=JSON.parse(gunzipSync(read('runtime.json.gz'),{maxOutputLength:16*2**20}));
 assert.equal(Object.keys(packed).length,108);
 for(const [name,digest] of [['aios-v2.exe',exe],...manifest.kernels.map(k=>['src/'+k.key+'.h',k.sha256])]){
  assert.equal(sha(Buffer.from(packed[name],'base64')),digest,name);
 }
 const evaluated=evaluate(folder);
 assert.equal(evaluated.seed,2729358929);assert.equal(evaluated.prompts,16);assert.equal(evaluated.fresh,4);
 assert.equal(evaluated.all.length,4);
 const reference=evaluated.all.find(a=>a.p===2);
 assert(!reference.diagnostic);
 const expected=['53.54','69.62','89.07','111.35','127.31'];
 const original=[40,60,80,100,120];
 assert.equal(reference.result.length,5);
 for(const [i,r] of reference.result.entries()){
  assert.equal(r.w,1<<i);
  assert.equal(r.passes.length,2);
  for(const pass of r.passes){assert.equal(pass.steps,639);assert(pass.tps>=original[i]);}
  assert.equal(r.tps.toFixed(2),expected[i]);
  console.log(r.w+' lanes',r.passes.map(x=>x.tps.toFixed(2)).join(' / '),'combined',expected[i],'>=',original[i]);
 }
 const {quality:q}=evaluated;
 assert.deepEqual([q.pass,q.graded,q.newPass,q.newTotal],[4,5,3,4]);assert.deepEqual(q.failed,[15]);
 const data=JSON.parse(read('results.json'));
 assert.equal(data.items.length,640);
 assert.equal(new Set(data.items.filter(x=>x.stop==='limit').map(x=>x.id)).size,9);
 console.log('0318 long only, policy 2. 640 outputs; strict 4/5; new 3/4; failed #15; nine capped.');
 console.log('Verified executable and 107 shader headers:',exe);
 return {manifest,plan,packed};
}
function restore({manifest,plan,packed}){
 const {dir,files}=plan;
 assert(/^output\/aios-v2-q4-accelerated\/[a-f0-9]{20}$/.test(dir));
 // An existing build is never replaced, even if it has the same sources.
 for(const d of ['output','output/aios-v2-q4-accelerated',dir,dir+'/src']){
  if(fs.existsSync(d)){
   const st=fs.lstatSync(d);assert(st.isDirectory()&&!st.isSymbolicLink(),'Unsafe directory '+d);
  }else fs.mkdirSync(d);
 }
 const targets=new Map(Object.entries(packed).map(([k,x])=>[k,Buffer.from(x,'base64')]));
 for(const [name,file] of files)targets.set('src/'+name,fs.readFileSync(file));
 targets.set('native.json',read('bindings.json'));
 for(const [name,data] of targets){
  assert(/^(aios-v2\.exe|native\.json|src\/[\w-]+\.(h|hpp|cpp|hlsl))$/.test(name));
  const dest=path.join(dir,name);
  if(fs.existsSync(dest)){
   assert(fs.lstatSync(dest).isFile()&&sha(fs.readFileSync(dest))===sha(data),'Different existing file '+dest);
  }
 }
 for(const [name,data] of targets){
  const dest=path.join(dir,name);
  if(!fs.existsSync(dest))fs.writeFileSync(dest,data,{flag:'wx'});
 }
 assert.deepEqual(inspect(dir),manifest);
 console.log('Exact runtime ready:',dir+'/aios-v2.exe');
}
if(require.main===module){
 assert(process.argv.length<=3&&[undefined,'--verify','--restore'].includes(process.argv[2]));
 const checked=verify();
 if(process.argv[2]==='--restore')restore(checked);
}
module.exports={verify,restore};
