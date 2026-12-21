// Materialize only selected AIOS modules from the immutable CPU commit.
// Never read from or write to the original engine's working tree.
const fs=require('node:fs'),path=require('node:path'),{execFileSync}=require('node:child_process');
const git=(...args)=>execFileSync('git',args,{cwd:path.dirname(__dirname)});
const base='dc990507d0295199b2dd830111246038c8ab6856';
const prefix='aios-inference/', out=path.resolve(__dirname,'../output/35-lab-src');
const selected=/^src\/(?:[^/]+\.rs|kernel\/.+\.rs|host\/(?:(?:adaptive|aios_fmt|cpu|generic|generic\/resident|gguf|guide|kvcache|mapping|onnx|q8_packed|reuse|safetensors|scheduler|scheduler\/history|generic_guide|transposed|working_set)\.rs|qwen4\/.*\.rs))$/;
const files=new Map();
for(const line of git('ls-tree','-r',base,prefix+'src').toString().trim().split('\n')){
    const [meta,name]=line.split('\t'), local=name.slice(prefix.length);
    if(selected.test(local)&&local!=='src/lib.rs') files.set(local,meta.split(' ')[2]);
}
function overlay(dir){
    for(const e of fs.readdirSync(path.join(__dirname,dir),{withFileTypes:true})){
        const p=dir+'/'+e.name;
        if(e.isDirectory())overlay(p);
        else if(e.isFile()&&p.endsWith('.rs')) files.set(p,null);
    }
}
overlay('src');
const blobs=Array.from(files.values()).filter(Boolean);
const data=execFileSync('git',['cat-file','--batch'],{cwd:__dirname,input:blobs.join('\n')+'\n',maxBuffer:16<<20});
let offset=0;
for(const [name,oid] of files){
    let bytes;
    if(oid){
        const end=data.indexOf(10,offset),[hash,type,len]=data.toString('utf8',offset,end).split(' ');
        if(hash!==oid||type!=='blob')throw Error('Unexpected git object for '+name);
        bytes=data.subarray(end+1,end+1+Number(len));
        offset=end+2+Number(len);
    }else bytes=fs.readFileSync(path.join(__dirname,name));
    const dst=path.join(out,name);
    fs.mkdirSync(path.dirname(dst),{recursive:true});
    if(!fs.existsSync(dst)||!fs.readFileSync(dst).equals(bytes))fs.writeFileSync(dst,bytes);
}
console.log('CPU base',base,'lab modules',files.size-blobs.length,'shared modules',blobs.length);
