// Build a model-bound guide with the CPU teacher. Never read live chat logs.
// Both routes take an explicit, independently chosen calibration file.
const {spawnSync}=require('node:child_process');
const fs=require('node:fs');
const path=require('node:path');
const [source,calibration,destination]=process.argv.slice(2);
if (!source||!calibration||!destination)
  throw Error('Expected MODEL.gguf or models/qwen4-parts, calibration TSV, and new .bin path');
if (!fs.statSync(calibration).isFile()||fs.existsSync(destination))
  throw Error('Expected a calibration file and a new output path');
const exe=name=>path.resolve('aios-inference/target/release/examples',name+'.exe');
const env={...process.env};
for (const k of ['AIOS_CPU_AUTO','AIOS_CPU_HEADER','AIOS_CPU_GUIDE','AIOS_Q4_MTP','AIOS_CPU_KV','AIOS_CPU_PACK_DRAFT','AIOS_CPU_ADAPT','AIOS_CPU_PREFIX','AIOS_QWEN4_EXE']) delete env[k];
function run(command,args){
  const result=spawnSync(command,args,{env,stdio:'inherit'});
  if(result.error)throw result.error;
  if(result.status!==0)throw Error('CPU calibration failed, see log above');
}
if (fs.statSync(source).isFile() && path.extname(source).toLowerCase()==='.gguf') {
  run(exe('guide'),['fit',source,calibration,destination]);
} else if (path.resolve(source)===path.resolve('models/qwen4-parts')){
  const cfg=JSON.parse(fs.readFileSync(path.join(source,'config.json'),'utf8')).text_config;
  if(cfg.model_type!=='qwen4_moe_text')throw Error('Unsupported text adapter');
  if(!fs.existsSync('output/qwen4-q8-v1/complete'))throw Error('Pack the trusted Q8 cache first');
  env.AIOS_QWEN4_EXE=exe('qwen4');
  run(process.execPath,['tools/qwen4-cpu.cjs','--set='+calibration,'48','88','--fit-guide='+destination]);
} else {
  throw Error('No trained CPU adapter for this container or architecture');
}
console.log(JSON.stringify({model:source,guide:destination,bytes:fs.statSync(destination).size}));
