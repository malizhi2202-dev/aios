const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const old='output/cpu-pipe',root='output/cpu-route',src=root+'/route';
const read=p=>fs.readFileSync(p,'utf8').replaceAll('\r\n','\n');
const frozen=read(old+'/fresh/frozen.txt');
assert.equal(frozen,read('docs/benchmark/inference-sets/records/0023-cpu-pipe/fresh/frozen.txt'));
for(const line of frozen.trim().split('\n')){
 const [h,p]=line.split('  ');
 if(p.startsWith(old+'/'))assert.equal(crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex'),h,p);
}
fs.mkdirSync(root);
fs.cpSync(old+'/pipe',src,{recursive:true});
for(const f of ['heads.bin','tails.bin'])fs.copyFileSync(old+'/'+f,root+'/'+f);
function once(s,a,b){assert.equal(s.split(a).length,2,a);return s.replace(a,()=>b);}
function patch(f,fn){
 const p=src+'/'+f,s=read(p);const z=fn(s);assert.notEqual(z,s);fs.writeFileSync(p,z);
}
patch('src/host/transposed.rs',s=>{
 s=s.replaceAll('        blocks: Vec<Q','        route:[u8;65],\n        blocks: Vec<Q')
 .replaceAll('Self::Q6 { blocks, rows, nb }','Self::Q6 { blocks, rows, nb,route:[0;65] }')
 .replaceAll('Transposed::Q6 { blocks, rows, nb }','Transposed::Q6 { blocks, rows, nb,.. }')
 .replaceAll('Transposed::Q6{blocks,rows,nb}','Transposed::Q6{blocks,rows,nb,..}')
 .replaceAll('cached:Vec::new(),','cached:Vec::new(),route:[0;65],');
 s=once(s,'    if let Transposed::Q4{cached,rows:2560','    if acts.len()>8 && try_route(mat,g0,g1,acts,out,batch_stride){return;}\n    if let Transposed::Q4{cached,rows:2560');
 s=once(s,'    if let Transposed::Q4{cached,rows:9728',
 '    if acts.len()>8 {\n        let n=acts.len();let g=gate.table()[n];let u=up.table()[n];\n        if g|u!=0 {let width_of=|x:u8|if x==0{width(n,false,false)}else{x as usize};\n            return unsafe{pipe_gate(gate,up,width_of(g),width_of(u),9728,g0,g1,acts,out)};}\n    }\n    if let Transposed::Q4{cached,rows:9728');
 s=once(s,'pipe_gate(gate,up,w,9728','pipe_gate(gate,up,w,w,9728');
 s=once(s,'    ub: &Transposed,\n    w:usize,','    ub: &Transposed,\n    w:usize,uw:usize,');
 s=once(s,'project_tile(ub,rg,acts,w,','project_tile(ub,rg,acts,uw,');
 return [s,read(__dirname+'/route.rs'),read(__dirname+'/calibrate.rs')].join('\n');
});
patch('src/host/mod.rs',s=>{
 s=once(s,'let mut rep=rep;','let mut rep=rep;rep.attach(offset);');
 s=once(s,'||transposed::pipe_mode()&4==0','||act.len()>8');
 s=once(s,'    let up=offset+14018560;','    let up=offset+14018560;\n    if !matches!(self.home.get(&(offset,bytes)),Some(Home::Transposed(g)) if g.use_stream(act.len())){return false;}');
 return s+'\nimpl Runtime{pub fn calibrate(&mut self,data:&[u8]){transposed::calibrate(self.cpu.as_mut().unwrap(),data);}}\n';
});
patch('examples/paired_cpu.rs',s=>once(s,' aios_inference::look::init();',' if env::var_os("CALIBRATE").is_some(){rt.calibrate(m.bytes());return;}\n aios_inference::look::init();'));
