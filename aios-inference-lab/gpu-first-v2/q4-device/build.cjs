'use strict';
// A stand-alone Windows build. Generate every shader locally before compiling
// C++. No inherited DXIL, CUDA or external inference/runtime library.
const fs=require('node:fs'),assert=require('node:assert/strict');
const cp=require('node:child_process'),{createHash}=require('node:crypto');
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r','');
const hash=f=>createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const base='output/aios-v2-q4-device';
const sources=dir=>fs.readdirSync(dir).filter(f=>/\.(hlsl|hpp|cpp)$/.test(f)).sort();
function stages(dir){
 const dev=read(dir+'/src/device.hpp');
 const list=[...dev.matchAll(/\{k(\w+),sizeof\(k\1\)\}/g)].map(m=>m[1]);
 assert(list.length>=65&&list.length===new Set(list).size);
 assert(dev.includes('stages['+list.length+'];'));
 for(const k of list)assert(dev.includes('#include "'+k+'.h"'),k);
 return list;
}
function audit(dir){
 const binaries=stages(dir).map((key,stage)=>{
  const file=dir+'/src/'+key+'.h',d=read(file);
  const h=d.match(/^; shader hash: ([0-9a-f]{32})$/m);
  assert(h&&d.includes(' k'+key+'[]'),key+' missing compiled bytes');
  const registers=[...d.matchAll(/^;\s+([XZ])\s+texture\s+struct\s+r\/o\s+T\d+\s+(t\d+)\s+1\s*$/gm)].map(m=>m[1]+':'+m[2]);
  for(const binding of registers)assert(['X:t4','Z:t1'].includes(binding),key+' '+binding);
  const ir=d.split('#endif')[0].replace(/^;.*$/gm,'');
  assert(!/\b211000\b/.test(ir),'old RoPE '+key);
  if(['fullQK','cachePlan','cacheRank','packedGate','packedDown','convQkv'].includes(key)){
   assert(registers.includes('Z:t1')&&registers.includes('X:t4'),key+' layer inputs');
  }
  if(['cachePlan','cacheRank'].includes(key))for(const offset of [12016,12017,12018])assert(ir.includes(String(offset)),key+' control word');
  if(['packedGate','packedDown','middle','merge'].includes(key))assert(/\b19000000\b/.test(ir),key+' sequence bank');
  if(key.startsWith('batch')){
   assert(/^;\s+requestOutput\s+UAV\s+struct.*\bu2\s+16\s*$/mi.test(d),key+' descriptor array');
   assert(!registers.includes('Z:t1'),key+' must be independent of prompt positions');
  }
  return {key,stage,registers,dxil:h[1],sha256:hash(file)};
 });
 return binaries;
}
function runCmd(dir,name,commands){
 const file=dir+'/'+name+'.cmd';
 const script=['@echo off','setlocal',
 'for /f "usebackq tokens=*" %%V in (`"%ProgramFiles(x86)%\\Microsoft Visual Studio\\Installer\\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%V"',
 'if not defined VSPATH exit /b 1','call "%VSPATH%\\VC\\Auxiliary\\Build\\vcvars64.bat" || exit /b 1',
 ...commands.map(s=>s+' || exit /b 1'),'exit /b 0',''].join('\r\n');
 fs.writeFileSync(file,script);
 cp.execFileSync('cmd.exe',['/d','/c',file.replaceAll('/','\\')],{stdio:'inherit',windowsHide:true});
}
function sourceHashes(dir){
 return Object.fromEntries(sources(dir).map(f=>[f,hash(dir+'/'+f)]));
}
function validate(dir=base){
 const s=JSON.parse(read(dir+'/native.json'));
 assert.deepEqual(s.inputs,sourceHashes(dir+'/src'));
 assert.deepEqual(s.kernels,audit(dir));
 assert.equal(s.program,hash(dir+'/aios-v2.exe'));
 return s;
}
function build(dir=base,prepare=null,verify=null){
 assert(/^output\/(?:aios-v2-q4-device|aios-lab-\d{4}-q4)$/.test(dir));
 const src=dir+'/src/',exe=dir+'/aios-v2.exe';
 if(fs.existsSync(exe)){
  const s=validate(dir);
  if(!prepare)assert.deepEqual(s.inputs,sourceHashes(__dirname),'source changed after freeze');
  if(verify)verify(s.kernels);
  return s;
 }
 fs.mkdirSync(src,{recursive:true});
 for(const f of sources(__dirname))fs.copyFileSync(__dirname+'/'+f,src+f);
 if(prepare)prepare(src);
 const inputs=sourceHashes(src),d=dir.replaceAll('/','\\');
 const common=' -D STREAM=1 -D STATE_CHAIN=1 -D ATTN_MIX=1 -D ATTN_PROJ=1 -D ATTN_LINEAR=1 -D LIVE=1';
 runCmd(dir,'shaders',stages(dir).map(k=>'dxc.exe'+common+(k.startsWith('batch')?' -D BATCH_OUTPUT=1':'')+
  ' -T cs_6_4 -E '+k+' -O3 -Fh "'+d+'\\src\\'+k+'.h" -Vn k'+k+' "'+d+'\\src\\moe.hlsl"'));
 const kernels=audit(dir);
 if(verify)verify(kernels);
 assert.deepEqual(inputs,sourceHashes(src));
 runCmd(dir,'compile',['cl.exe /nologo /O2 /EHsc /std:c++17 /MD /Fo"'+d+'\\v2.obj" "'+d+'\\src\\stream.cpp" /link d3d12.lib dxgi.lib /OUT:"'+d+'\\aios-v2.exe"']);
 const manifest={inputs,kernels,program:hash(exe)};
 fs.writeFileSync(dir+'/native.json',JSON.stringify(manifest,null,1)+'\n',{flag:'wx'});
 return validate(dir);
}
if(require.main===module)console.log(build().program);
module.exports={build,validate,stages,audit,sourceHashes,hash,base};
