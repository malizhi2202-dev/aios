const fs=require('node:fs'),assert=require('node:assert/strict'),{spawnSync}=require('node:child_process');
const d=__dirname+'/',exe='output/aios-lab/release/aios-lab.exe';
const size=process.argv[2],check=process.argv.includes('--check');
assert.ok(['4','06'].includes(size));
const input=fs.readFileSync('docs/benchmark/inference-sets/records/0054-gguf-resident/ids.tsv','utf8').split(/\r?\n/)[0];
const gold=JSON.parse(fs.readFileSync(d+'../20261221-general-lab/final/'+size+'.txt','utf8').split(/\r?\n/)[0]).ids;
const model=JSON.parse(fs.readFileSync(d+size+'-verify.json')).args[1];
const opts={AIOS_CPU_TILE_MODE:'matrix',AIOS_LAB_GGUF_DX12:'head'};
function run(kind,args,line,env=opts,text=false){
 const file=d+size+'-'+kind+'.json';
 const request={args,line,env};
 if(!check){
   const base=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
   const {status,stdout,stderr}=spawnSync(text?process.execPath:exe,args,{input:line,env:{...base,...env},encoding:'utf8',windowsHide:true});
   fs.writeFileSync(file,JSON.stringify({request,status,stdout,stderr},null,2)+'\n',{flag:'wx'});
 }
 const data=JSON.parse(fs.readFileSync(file));
 assert.deepEqual(data.request,request);return data;
}
const eos=run('stop',['generate',model,'16','8',String(gold[0])],input+'\n');
assert.equal(eos.status,0);assert.deepEqual(JSON.parse(eos.stdout),{input:input.split(' ').length,stop:'eos',ids:[gold[0]]});
assert.match(eos.stderr,/dx6_calls=1 vectors=1 checked_logits=0/);
const invalid=run('bad',['generate',model,'16','8'],input+'\n',{...opts,AIOS_LAB_GGUF_DX12:'unsupported'});
assert.notEqual(invalid.status,0);assert.match(invalid.stderr,/must be off, head or verify/);
const alias=size==='4'?'4B':'0.6B';
const chat=run('ask',['aios-inference-lab/ask.cjs',alias,'介绍下共振。','16','dx12'],'',{},true);
assert.equal(chat.status,0);
assert.match(chat.stderr,/dx6_calls=16 vectors=16 checked_logits=0/);
assert.equal(chat.stdout.trimEnd(),fs.readFileSync(d+'../20261221-general-lab/'+alias+'-text.txt','utf8').trimEnd());
for(const [tag,line,extra,reason] of [
 ['empty',input+'|',[],/empty lane/],
 ['overflow',Array(9).fill(input).join('|'),[],/2\.\.8 lanes/],
 ['batch-stop',input+'|'+input,['151645'],/no stop IDs/],
]){
 const rejected=run(tag,['generate',model,'16','8',...extra],line+'\n');
 assert.ok(Number.isInteger(rejected.status)&&rejected.status!==0);
 assert.match(rejected.stderr,reason);
 assert.equal(rejected.stdout,'');
}
console.log(size,'first-token stop, invalid-mode rejection, text replay and three invalid batch tests passed');
