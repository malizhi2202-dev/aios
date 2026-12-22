// --workspace pins the tested release. An optional local 0098 rebuild stays separate.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const {createHash} = require('node:crypto');
const {execFileSync, spawnSync} = require('node:child_process');
const root = path.resolve(__dirname, '..');
const records = path.join(root,'docs/benchmark/records/lab-q8-restore-0097-0098');
const [version,...args] = process.argv.slice(2);
if(version!=='0098'){
  console.error('This release retains only Lab 0098. Use node tools/qwen4-history.cjs 0098 --workspace --check');
  process.exit(2);
}
const snapshot = require(path.join(records,'recovered.json'))[version];
const active = args.indexOf('--workspace');
if(active>=0){
  args.splice(active,1);
  if(args.includes('--build'))throw Error('--build is only supported for isolated snapshots');
}
const isolated=path.join(root,'output','aios-lab-recovered',version);
const dir = active<0 && (args.includes('--build') ||
  fs.existsSync(path.join(isolated,'output/aios-lab/release/aios-lab.exe'))) ? isolated : root;
const archive = path.join(records,snapshot.archive);
const exe = path.join(dir,'output/aios-lab/release/aios-lab.exe');
const hash = f => createHash('sha256').update(fs.readFileSync(f)).digest('hex');
function verify(file,expected){
  if(hash(file)!==expected)throw Error('源码或归档与恢复清单不符，请保留现场并核对 '+file);
}
function checkedRun(program,params,options){
  const result=spawnSync(program,params,{stdio:'inherit',cwd:root,...options});
  if(result.error)throw result.error;
  if(result.status!==0)process.exit(result.status??1);
}
function sourceCheck(){
  verify(archive,snapshot.sha256);
  for(const [file,digest] of Object.entries(snapshot.sources))verify(path.join(dir,file),digest);
  // prepare.cjs overlays every local Rust file, including untracked modules.
  for(const file of fs.readdirSync(path.join(dir,'aios-inference-lab/src'),{recursive:true})){
    const key='aios-inference-lab/src/'+file.replaceAll('\\','/');
    if(key.endsWith('.rs')&&!Object.hasOwn(snapshot.sources,key))throw Error('额外源码 '+key);
  }
}
if(args.length===1 && args[0]==='--build'){
  verify(archive,snapshot.sha256);
  if(!fs.existsSync(dir)){
    fs.mkdirSync(dir,{recursive:true});
    checkedRun('tar.exe',['-xzf',archive,'-C',dir]);
  }
  sourceCheck();
  // The unchanged prepare.cjs reads the immutable CPU tree using repository-root paths.
  const gitDir=execFileSync('git',['rev-parse','--absolute-git-dir'],{cwd:root,encoding:'utf8'}).trim();
  checkedRun('cmd.exe',['/d','/c','tools\\Build-Qwen4Dx.cmd','general'],{
    cwd:dir,env:{...process.env,GIT_DIR:gitDir,GIT_WORK_TREE:dir}
  });
  process.exit(0);
}
if(!fs.existsSync(exe))throw Error('请先运行 node tools/restore-0098.cjs');
sourceCheck();
if(dir===root){
  for(const [name,digest] of Object.entries(snapshot.artifacts)){
    verify(path.join(path.dirname(exe),name),digest);
  }
}
if(args.length===1 && args[0]==='--check'){
  console.log('Verified',version,Object.keys(snapshot.sources).length,'files');
  for(const [name,original] of Object.entries(snapshot.artifacts)){
    const digest=hash(path.join(path.dirname(exe),name));
    console.log(name,digest,digest===original?'matches recorded rebuild':'different build');
  }
  process.exit(0);
}
// Keep the two profiles separate even when a terminal still has experimental flags.
const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.toUpperCase().startsWith('AIOS_')));
env.AIOS_QWEN4_EXE=exe;
const wave=args.findIndex(s=>s.startsWith('--wave='));
if(wave>=0){
  const value=args.splice(wave,1)[0].slice(7);
  if(!/^[1248]$/.test(value))throw Error('--wave must be 1, 2, 4 or 8');
  env.AIOS_CPU_WAVE=value;
}
const fixed=require('./qwen4-history-replay.cjs').plan(root,dir,version,env.AIOS_CPU_WAVE,args);
if(fixed){
  checkedRun(process.execPath,fixed.args,{env:{...env,...fixed.opts}});
  process.exit(0);
}
if(version==='0098')Object.assign(env,{
  AIOS_LAB_HOT_K:'42',AIOS_LAB_Q8_SLOTS:'104',AIOS_LAB_Q8_COMPACT:'1',
  AIOS_LAB_Q8_TOGETHER:'1',AIOS_LAB_Q8_SWAP:'1'
});
checkedRun(process.execPath,[path.join(dir,'aios-inference-lab/q8-auto.cjs'),...args],{env});

