// Functional replay, no speed ranking. Run from the repository root.
const fs=require('node:fs'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
const exe='output/aios-lab/release/aios-lab.exe';
const bank='docs/benchmark/inference-sets/records/';
const base=bank+'0054-gguf-resident/';
const read=p=>fs.readFileSync(p,'utf8');
const check=process.argv.includes('--check');
const dir=__dirname+'/';
const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
function save(p,s){fs.writeFileSync(dir+p,s,{flag:'wx'})}
function trial(id,cmd,args,opts,input=''){
  const config={cmd,args,opts};
  if(!check){
    save(id+'.json',JSON.stringify(config,null,2)+'\n');
    const result=spawnSync(cmd,args,{input,encoding:'utf8',env:{...env,...opts},windowsHide:true});
    save(id+'.txt',result.stdout||'');
    save(id+'.err.txt',result.stderr||String(result.error||''));
    assert.equal(result.status,0,id+' '+result.stderr);
  }
  const actual=JSON.parse(read(dir+id+'.json'));
  assert.deepEqual(actual.args,args);
  assert.deepEqual(actual.opts,opts);
  if(cmd===exe)assert.equal(actual.cmd,exe);
  return read(dir+id+'.txt');
}
const input=read(base+'ids.tsv'),rows=input.trim().split(/\r?\n/);
assert.equal(rows.length,32);
let fail=0;
for(const [size,file,packed] of [['4','Qwen3-4B-Instruct-2507',253],['06','Qwen3-0.6B',197]]){
  const opts={AIOS_CPU_TILE_MODE:'matrix'};
  const args=['generate','models/'+file+'-Q4_K_M.gguf','16','8'];
  const got=trial(size,exe,args,opts,input).trim().split(/\r?\n/).map(l=>JSON.parse(l));
  assert.match(read(dir+size+'.err.txt'),new RegExp('ready backend=cpu format=Gguf arch=qwen3 .*threads=8 kv=fp16 repacked='+packed));
  const ref=read(base+size+'-0.txt').split(/\r?\n/).filter(l=>l.startsWith('result ')).slice(0,32).map(l=>JSON.parse(l.split(' ids=')[1])[0]);
  assert.equal(ref.length,32);assert.equal(got.length,32);
  const diff=[];
  for(const [i,x] of got.entries()){
    assert.equal(x.input,rows[i].trim().split(/\s+/).length);
    assert.equal(x.stop,'limit');assert.equal(x.ids.length,16);
    const at=x.ids.findIndex((v,j)=>v!==ref[i][j]);
    if(at!==-1)diff.push({id:i,at,expected:ref[i][at],actual:x.ids[at]});
  }
  fail+=diff.length;
  console.log(size,got.length,'requests',got.length*16,'tokens',JSON.stringify(diff));
}
const ref=read(bank+'0068-q8-cold/q8-v42fs96-quick-a.txt');
const opts=JSON.parse(read(bank+'0081-q8-combined/q8-k42rxs96-quick-both.txt').split('\n')[0]).opts;
opts.AIOS_QWEN4_EXE=exe;
opts.AIOS_LAB_HOT_PROFILE=bank+'0066-q8-hot/routes.tsv';
const result=trial('35',process.execPath,['tools/qwen4-cpu.cjs','--set='+bank+'0068-q8-cold/quick.tsv','16','96'],opts);
const outputs=t=>t.split(/\r?\n/).filter(l=>/^(request|done)=/.test(l)).map(l=>l.replace(/ ttft=\S+ total=\S+ /,' '));
assert.equal(outputs(ref).length,8);assert.deepEqual(outputs(result),outputs(ref));
const diagnostics=read(dir+'35.err.txt');
assert.match(diagnostics,/dx12_calls=[1-9]\d* heads=[1-9]/);
assert.match(diagnostics,/hot_vectors=[1-9]/);
console.log('35B: 4 matches including stop reasons, DX12 head and hot experts active');
assert.equal(fail,0);
