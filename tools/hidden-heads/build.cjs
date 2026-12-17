const fs=require('node:fs'),cp=require('node:child_process'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve('output',process.argv[2]||'hidden-heads'),mode=process.argv[3]||'bench',dir=root+'/'+mode+'-src';
assert.equal(path.dirname(root),path.resolve('output'));
assert(['collect','bench'].includes(mode));
if(!fs.existsSync(root))fs.mkdirSync(root);
fs.mkdirSync(dir);
for(const f of ['src','examples','Cargo.toml','Cargo.lock'])fs.cpSync('aios-inference/'+f,dir+'/'+f,{recursive:true});
function patch(file,changes){
 const name=dir+'/'+file;let s=fs.readFileSync(name,'utf8').replaceAll('\r\n','\n');
 for(const [a,b] of changes){assert.equal(s.split(a).length,2,a);s=s.replace(a,()=>b)}
 fs.writeFileSync(name,s)
}
patch('src/core.rs',[['    fn prefill(\n','    fn hidden_row(&self,_row:usize,_out:&mut[f32;2560]){unreachable!()}\n    fn prefill(\n']]);
patch('src/host/mod.rs',[['    fn prefill(\n','    fn hidden_row(&self,row:usize,out:&mut[f32;2560]){assert!(matches!(self.policy,Policy::Tensor));self.resident.as_ref().unwrap().copy_hidden(self.device.as_ref().unwrap(),row,out).unwrap()}\n    fn prefill(\n']]);
patch('src/host/resident.rs',[['    fn compute(\n','    pub(in crate::host) fn copy_hidden(&self,d:&Device,row:usize,out:&mut[f32;2560])->Result<(),String>{\n        assert!(row<192);let addr=self.tensor.as_ref().unwrap().workspace+(HIDDEN_OFFSET+row*10240) as u64;\n        check!((d.driver.cuMemcpyDtoH_v2)(out.as_mut_ptr().cast(),addr,10240));Ok(())\n    }\n    fn compute(\n']]);
if(mode==='collect'){
 patch('src/core.rs',[['mod kernel;','mod kernel;\npub mod capture;']]);
 fs.copyFileSync(__dirname+'/capture.rs',dir+'/src/capture.rs');
 patch('src/service.rs',[
  ['                let id = picks[j];','                let id = picks[j];\n                if id<151643{super::capture::push(backend,heads[j],r.id,r.len-r.prompt_len,id);}']
 ]);
 patch('examples/workload.rs',[
  ['            let warm = batch == 0;','            aios_inference::capture::batch(batch);\n            let warm = batch == 0;'],
  ['    rt.report();','    aios_inference::capture::batch(12);\n    rt.report();']
 ]);
}else require('./instrument.cjs')({patch,root,dir,fs});
cp.execFileSync('cargo',['build','--release','--locked','--offline','--features','host','--example','workload'],{
 cwd:dir,stdio:'inherit',env:{...process.env,CARGO_TARGET_DIR:root+'/target-'+mode,RUSTFLAGS:'-C target-cpu=native'}});
fs.copyFileSync(root+'/target-'+mode+'/release/examples/workload.exe',root+'/'+mode+'.exe',fs.constants.COPYFILE_EXCL);
