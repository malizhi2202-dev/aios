const fs=require('node:fs'),cp=require('node:child_process'),path=require('node:path'),assert=require('node:assert/strict');
const out=path.resolve('output',process.argv[2]||'ffn-cluster'),dir=out+'/engine',F=9728;
fs.mkdirSync(dir);
for(const f of ['src','examples','Cargo.toml','Cargo.lock'])fs.cpSync('aios-inference/'+f,dir+'/'+f,{recursive:true});
const buf=fs.readFileSync(out+'/cluster.bin'),perm=new Uint16Array(buf.buffer,buf.byteOffset,buf.length/2);
const w=Array.from({length:36},()=>[]);
for(const line of fs.readFileSync('output/ffn-study/channels.csv','utf8').trim().split('\n').slice(1)){
 const [l,r,i,e]=line.split(',').map(Number);w[l][i]=e;
}
const sizes=w.map((row,l)=>[1e-5,0.02].map(budget=>{
 assert(Math.abs(row.reduce((a,b)=>a+b,0)-1)<1e-6);
 let n=F,loss=0;
 if(![0,6,35].includes(l)){
  while(n>F/2){
   const v=perm.subarray(l*F+n-16,l*F+n).reduce((s,i)=>s+row[i],0);
   if(loss+v>budget)break;
   loss+=v;n-=16;
  }
 }
 return n;
}));
fs.writeFileSync(out+'/sizes.txt',sizes.map(x=>x.join(' ')).join('\n'));
console.log('retained',sizes, [0,1].map(k=>sizes.reduce((s,z)=>s+z[k],0)/(36*F)));
fs.copyFileSync(__dirname+'/cluster.rs',dir+'/src/host/cluster.rs');
function patch(file, changes){
 const p=dir+'/'+file;let s=fs.readFileSync(p,'utf8').replaceAll('\r\n','\n');
 for(const [a,b] of changes){assert.equal(s.split(a).length,2,a);s=s.replace(a,b)}
 fs.writeFileSync(p,s)
}
patch('src/host/mod.rs',[
 ['mod transposed;','mod transposed;\npub mod cluster;'],
 ['let rep = if !self.repack_files.is_empty() {','let grouped = if rows==9728 && cols==2560 && !six {cluster::pack(pool,offset,weights)} else {None};\n                let rep = if let Some(t)=grouped {t} else if !self.repack_files.is_empty() {'],
 ['self.cpu\n                    .as_mut()\n                    .unwrap()\n                    .run_swiglu_transposed(act, g, u, out);','cluster::run(self.cpu.as_mut().unwrap(),gate_offset,g,u,act,out);'],
 ['let ids = self.cpu.as_mut().unwrap().run_pick_transposed(act, t);','cluster::charge(3,t.byte_len());\n                    let ids = self.cpu.as_mut().unwrap().run_pick_transposed(act, t);'],
 ['pool.run_transposed(t, j.act, out);','cluster::charge(if j.cols==9728 {1}else{2},t.byte_len());\n                    pool.run_transposed(t, j.act, out);'],
 ['self.cpu\n                    .as_mut()\n                    .unwrap()\n                    .run_grouped_transposed(act, mats, &mut dest);','for m in &mats{cluster::charge(2,m.byte_len())}\n                self.cpu.as_mut().unwrap().run_grouped_transposed(act,mats,&mut dest);']
]);
patch('examples/workload.rs',[
 ['let micros = start.elapsed().as_micros();','let micros = start.elapsed().as_micros();\n            aios_inference::host::cluster::report(batch);'],
 ['let (model, mut rt) =','assert_eq!(mode,"cpu");aios_inference::host::cluster::init();\n    let (model, mut rt) =']
]);
cp.execFileSync('cargo',['build','--release','--offline','--locked','--example','workload','--features','host'],{cwd:dir,stdio:'inherit',env:{...process.env,CARGO_TARGET_DIR:out+'/target',RUSTFLAGS:'-C target-feature=+avx2'}});
fs.copyFileSync(out+'/target/release/examples/workload.exe',out+'/bench.exe');
