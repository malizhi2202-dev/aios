// Extra check for order effects. Reuse the previously tested between-request switch.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto'),cp=require('node:child_process');
const root=path.resolve('output',process.argv[2]||'sky-replay'),src=root+'/pair-copy';
assert.equal(path.dirname(root),path.resolve('output'));
const gate='output/hidden-backends-v1/paired-src/src/look.rs';
assert.equal(crypto.createHash('sha256').update(fs.readFileSync(gate)).digest('hex'),'ccb2066cc1c7ff3e0f62b55b8d1ace99d7f8a40df9875fd53b3b1ebca8949882');
fs.cpSync(root+'/src-copy',src,{recursive:true,force:false,errorOnExist:true});
fs.copyFileSync(gate,src+'/src/look.rs');
let code=fs.readFileSync(src+'/examples/report.rs','utf8').replaceAll('\r\n','\n');
const start='                let mut service = Service::new(&mut state, model.bytes());';
const finish='            }\n        }\n    }\n    rt.report();';
assert.equal(code.split(start).length,2);assert.equal(code.split(finish).length,2);
code=code.replace(start,[
 '                for arm in [round%2,1-round%2] {',
 '                aios_inference::look::switch(arm==1);',
 '                println!("ARM\\t{round}\\t{offset}\\t{arm}");',start].join('\n'))
 .replace(finish,'                }\n'+finish);
fs.writeFileSync(src+'/examples/sky_pair.rs',code);
cp.execFileSync('cargo',['build','--release','--locked','--offline','--features','host','--example','sky_pair'],{
 cwd:src,stdio:'inherit',env:{...process.env,CARGO_TARGET_DIR:root+'/pair-target',RUSTFLAGS:'-C target-cpu=native'}});
fs.copyFileSync(root+'/pair-target/release/examples/sky_pair.exe',root+'/sky_pair.exe',fs.constants.COPYFILE_EXCL);
