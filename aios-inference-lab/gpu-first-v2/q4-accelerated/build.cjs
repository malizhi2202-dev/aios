'use strict';
// Project-owned DX12 code. Unchanged source files come from the audited
// q4-device tree. Never copy compiled shaders, experiment binaries or weights.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto'),{execFileSync}=require('node:child_process');
const {stages,hash,validate,sourceHashes,audit}=require('../q4-device/build.cjs');
const common=path.resolve(__dirname,'../q4-device');
function layout(){
 const files=new Map();
 for(const root of [common,__dirname])
  for(const name of Object.keys(sourceHashes(root))){
   assert(/^[a-zA-Z0-9_-]+\.(hpp|cpp|hlsl)$/.test(name));
   files.set(name,path.join(root,name));
  }
 const inputs=Object.fromEntries([...files].sort(([a],[b])=>a<b?-1:a>b?1:0).map(([name,file])=>[name,hash(file)]));
 const fingerprint=createHash('sha256').update(hash(__filename)).update(hash(common+'/build.cjs')).update(JSON.stringify(inputs)).digest('hex');
 return {files,inputs,dir:'output/aios-v2-q4-accelerated/'+fingerprint.slice(0,20)};
}
function inspect(dir){
 const expected=layout();
 assert.equal(dir,expected.dir,'Build does not match the selected sources');
 const result=validate(dir);
 assert.deepEqual(result.inputs,expected.inputs,'Unexpected GPU source or modified build');
 return result;
}
function run(dir,name,commands){
 const file=dir+'/'+name+'.cmd';
 const script=['@echo off','setlocal',
 'for /f "usebackq tokens=*" %%V in (`"%ProgramFiles(x86)%\\Microsoft Visual Studio\\Installer\\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%V"',
 'if not defined VSPATH exit /b 1','call "%VSPATH%\\VC\\Auxiliary\\Build\\vcvars64.bat" || exit /b 1',
 ...commands.map(s=>s+' || exit /b 1'),'exit /b 0',''].join('\r\n');
 fs.writeFileSync(file,script);
 execFileSync('cmd.exe',['/d','/c',file.replaceAll('/','\\')],{stdio:'inherit',windowsHide:true});
}
function build(){
 const {dir,files,inputs}=layout(),exe=dir+'/aios-v2.exe',src=dir+'/src/';
 if(fs.existsSync(dir+'/native.json'))return inspect(dir);
 assert(files.has('pipeline.hpp')&&files.has('cold.hpp'),'Missing GPU-First V2 accelerated sources');
 fs.mkdirSync(src,{recursive:true});
 for(const [name,file] of files)fs.copyFileSync(file,src+name);
 assert.deepEqual(sourceHashes(src),inputs);
 const rel=dir.replaceAll('/','\\'),shaders=stages(dir);
 assert(shaders.every(k=>/^[A-Za-z][A-Za-z0-9_]*$/.test(k)));
 const defines=' -D STREAM=1 -D STATE_CHAIN=1 -D ATTN_MIX=1 -D ATTN_PROJ=1 -D ATTN_LINEAR=1 -D LIVE=1';
 run(dir,'shaders',shaders.map(k=>'dxc.exe'+defines+(k.startsWith('batch')?' -D BATCH_OUTPUT=1':'')+
  ' -T cs_6_4 -E '+k+' -O3 -Fh "'+rel+'\\src\\'+k+'.h" -Vn k'+k+' "'+rel+'\\src\\moe.hlsl"'));
 const kernels=audit(dir);
 run(dir,'compile',['cl.exe /nologo /O2 /EHsc /std:c++17 /MD /Fo"'+rel+'\\v2.obj" "'+rel+'\\src\\stream.cpp" /link d3d12.lib dxgi.lib /OUT:"'+rel+'\\aios-v2.exe"']);
 assert.deepEqual(sourceHashes(src),inputs);
 fs.writeFileSync(dir+'/native.json',JSON.stringify({inputs,kernels,program:hash(exe)},null,1)+'\n',{flag:'wx'});
 return inspect(dir);
}
if(require.main===module)console.log(layout().dir,build().program);
module.exports={layout,inspect,build};
