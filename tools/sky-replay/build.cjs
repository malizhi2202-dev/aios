// Historical regression only. The predictor and the original timing loop are frozen.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto'),cp=require('node:child_process');
const root=path.resolve('output',process.argv[2]||'sky-replay'),src=root+'/src-copy';
const old='output/hidden-backends-v1/',archive='docs/benchmark/inference-sets/records/0015-hidden-backends/';
assert.equal(path.dirname(root),path.resolve('output'));
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const checked=[];
for(const line of fs.readFileSync(archive+'sha256.txt','utf8').trim().split(/\r?\n/)){
 const [hash,file]=line.split('  ');
 if(!file.startsWith(old+'bench-src/')&&![old+'heads.bin',old+'tails.bin'].includes(file))continue;
 assert.equal(sha(file),hash,file);checked.push(line);
}
assert(checked.length>20);
assert.equal(sha(old+'bench-src/examples/report.rs'),sha('aios-inference/examples/report.rs'));
fs.mkdirSync(root);
fs.cpSync(old+'bench-src',src,{recursive:true});
fs.writeFileSync(root+'/frozen.txt',checked.join('\n')+'\n');
for(const f of ['heads.bin','tails.bin'])fs.copyFileSync(old+f,root+'/'+f);
const file=src+'/examples/report.rs';
let code=fs.readFileSync(file,'utf8');
const addBefore=(anchor,insert)=>{
 assert.equal(code.split(anchor).length,2);
 code=code.replace(anchor,()=>insert+'\n'+anchor);
};
addBefore('    let (model, mut rt) = Runtime::open','    assert_eq!(mode,"cpu");\n    aios_inference::look::init();');
addBefore('                assert_eq!(s.peak, n);',
 '                println!("TRACE\\t{round}\\t{offset}\\t{}\\t{}\\t{}\\t{}\\t{}\\t{}\\t{}\\t{}\\t{:?}",s.evaluated_positions,s.opps,s.reads,s.hints,s.offered,s.verified,s.head_ns,s.copy_ns,s.depths);');
fs.writeFileSync(file,code);
cp.execFileSync('cargo',['build','--release','--locked','--offline','--features','host','--example','report'],{
 cwd:src,stdio:'inherit',env:{...process.env,CARGO_TARGET_DIR:root+'/target',RUSTFLAGS:'-C target-cpu=native'}});
fs.copyFileSync(root+'/target/release/examples/report.exe',root+'/report.exe',fs.constants.COPYFILE_EXCL);
console.log('frozen files',checked.length,'report',sha(root+'/report.exe'));
