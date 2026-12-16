const fs=require('node:fs'),path=require('node:path'),cp=require('node:child_process'),crypto=require('node:crypto');
const dir=path.resolve('output',process.argv[2]||'ffn-study'), copy=path.join(dir,'engine');
if(path.dirname(dir)!==path.resolve('output'))throw Error('use one run name');
fs.mkdirSync(dir);
for(const f of ['src','examples','Cargo.toml','Cargo.lock'])fs.cpSync('aios-inference/'+f,copy+'/'+f,{recursive:true});
const env={...process.env,RUSTFLAGS:'-C target-feature=+avx2',CARGO_TARGET_DIR:dir+'/target'};
function run(cmd,args,cwd=copy){
 const p=cp.spawnSync(cmd,args,{cwd,env,stdio:'inherit'}); if(p.status!==0)throw p.error||Error(cmd);
}
function build(name){
 run('cargo',['build','--release','--offline','--locked','--features','host','--example','workload']);
 fs.copyFileSync(dir+'/target/release/examples/workload.exe',dir+'/'+name+'.exe');
}
build('control');
function inject(file,anchor,code){
 const dest=copy+'/'+file,s=fs.readFileSync(dest,'utf8').replaceAll('\r\n','\n');
 if(s.split(anchor).length!==2)throw Error('unexpected anchor '+anchor);
 fs.writeFileSync(dest,s.replace(anchor,code+'\n'+anchor));
}
fs.copyFileSync(__dirname+'/probe.rs',copy+'/src/probe.rs');
inject('src/core.rs','mod kernel;', 'pub mod probe;');
inject('src/core.rs','            for (a, b) in x.iter_mut().zip(&self.y) {','            probe::observe(layer, act, x, &mut self.y);');
inject('src/core.rs','            for (a, b) in x.iter_mut().zip(&y) {','            probe::observe(layer, &act, &x, &mut y);');
inject('src/service.rs','                let id = picks[j];','                super::probe::commit(r.id, heads[j], picks[j]);');
inject('examples/workload.rs','            let warm = batch == 0;', '            aios_inference::probe::batch(batch);');
inject('examples/workload.rs','    eprintln!("mode={mode}', '    aios_inference::probe::init(model.bytes());');
build('probe');
const files=['control.exe','probe.exe','engine/src/probe.rs','engine/src/core.rs','engine/src/service.rs','engine/examples/workload.rs'];
fs.writeFileSync(dir+'/hashes.txt',files.map(f=>crypto.createHash('sha256').update(fs.readFileSync(dir+'/'+f)).digest('hex')+'  '+f).join('\n'));
