// Run from any directory: node tools/qwen3-resident.cjs 4B [max tokens]
const fs = require('node:fs');
const path = require('node:path');
const {spawn} = require('node:child_process');
const {createInterface} = require('node:readline');
const {models, tokenizer} = require('./cpu-tiles/prompt.cjs');
process.chdir(path.resolve(__dirname,'..'));
const [size, limit='128'] = process.argv.slice(2);
if (!['0.6B','4B'].includes(size) || !/^\d+$/.test(limit) || +limit<1 || +limit>2000)
  throw Error('Usage: node tools/qwen3-resident.cjs 0.6B|4B [1..2000]');
const exe = process.env.AIOS_GUIDE_EXE || 'output/resident-auto/release/examples/guide.exe';
if (!fs.existsSync(exe)) throw Error('Build guide first. See aios-inference/README.md');
const {prompt,decode} = tokenizer();
const args = ['resident',models[size==='4B'?0:1],limit,'8'];
if (size==='4B') args.push(models[1]);
const child = spawn(exe,args,{stdio:['pipe','pipe','inherit'],
  env:{...process.env,AIOS_CPU_TILE_MODE:'matrix'}});
const input=createInterface({input:process.stdin,crlfDelay:Infinity});
input.on('line',line=>{
  if(input.closed)return;
  const text=line.trim();
  if(!text)return;
  if(text==='/exit'){input.close();return}
  if(text==='/pages'){child.stdin.write('\n');return}
  if(Buffer.byteLength(text)>8192){console.error('输入过长');return}
  const ids=prompt(text);
  if(ids.length+Number(limit)>2048){console.error('输入和输出合计最多 2048 token');return}
  child.stdin.write(ids.join(' ')+'\n');
});
input.on('close',()=>child.stdin.end());
child.stdin.on('error',err=>{if(err.code!=='EPIPE')throw err});
child.on('close',code=>{input.close(); process.stdin.pause(); process.exitCode=code??1});
createInterface({input:child.stdout}).on('line',line=>{
  if(line.startsWith('result ')){
    const [ids]=JSON.parse(line.split(' ids=')[1]);
    console.log(decode(ids));
  }else{
    console.error(line);
    if(line.startsWith('ready ')) console.error('每行一个独立问题，/pages 查看权重驻留，/exit 退出。');
  }
});
