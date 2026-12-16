const fs=require('node:fs'),cp=require('node:child_process'),path=require('node:path'),assert=require('node:assert/strict');
const out=path.resolve('output',process.argv[2]||'ffn-route'),kind=process.argv[3]||'bench';
assert(path.dirname(out)===path.resolve('output')&&['cal','bench'].includes(kind));
const dir=out+'/'+kind+'-src';
fs.mkdirSync(dir);
for(const f of ['src','examples','Cargo.toml','Cargo.lock'])fs.cpSync('aios-inference/'+f,dir+'/'+f,{recursive:true});
function patch(file, changes){
 const p=dir+'/'+file;let s=fs.readFileSync(p,'utf8').replaceAll('\r\n','\n');
 for(const [a,b] of changes){assert.equal(s.split(a).length,2,a);s=s.replace(a,()=>b)}
 fs.writeFileSync(p,s)
}
const anchor='self.cpu\n                    .as_mut()\n                    .unwrap()\n                    .run_swiglu_transposed(act, g, u, out);';
if(kind==='cal'){
 patch('src/host/mod.rs',[[anchor,
 'if gate_offset == 5957216+319075840+2*63888384+35861504 { '+
 'use std::io::Write; let pool=self.cpu.as_mut().unwrap(); let mut temp=vec![0f32;out.len()]; pool.run_transposed(g,act,out);pool.run_transposed(u,act,&mut temp);'+
 'let mut f=std::io::BufWriter::new(std::fs::OpenOptions::new().create(true).append(true).open("cal.bin").unwrap());f.write_all(&(act.len() as u32).to_le_bytes()).unwrap();'+
 'for (t,a) in act.iter().enumerate(){for v in a.q[..2560].iter().map(|&q|q as f32*a.step).chain(out[t*9728..][..9728].iter().copied()).chain(temp[t*9728..][..9728].iter().copied()){f.write_all(&v.to_le_bytes()).unwrap()}}f.flush().unwrap();crate::swiglu_slice(out,&temp);}else{'+anchor+'}']]);
 assert(!fs.existsSync(out+'/cal.bin'));
}else{
 require('./instrument.cjs')({fs,dir,out,patch,anchor});
}
cp.execFileSync('cargo',['build','--release','--offline','--locked','--example','workload','--features','host'],{cwd:dir,stdio:'inherit',env:{...process.env,CARGO_TARGET_DIR:out+'/target-'+kind,RUSTFLAGS:'-C target-feature=+avx2'}});
fs.copyFileSync(out+'/target-'+kind+'/release/examples/workload.exe',out+'/'+kind+'.exe',fs.constants.COPYFILE_EXCL);
