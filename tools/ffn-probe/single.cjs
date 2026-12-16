// Re-run greedy generation with one final-layer quantized coordinate removed, holding its scale fixed.
const fs=require('node:fs'),cp=require('node:child_process'),path=require('node:path'),assert=require('node:assert/strict');
const run=path.resolve('output',process.argv[2]||'ffn-study'),dir=run+'/single';
const model=path.resolve('models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf');
const set=path.resolve(fs.readFileSync(run+'/set.txt','utf8').trim());
fs.mkdirSync(dir);fs.cpSync(run+'/engine',dir,{recursive:true});
const src=dir+'/src/core.rs';
let s=fs.readFileSync(src,'utf8');
for(const [needle,act] of [['quant_par(backend, act, &self.gate, F);','act'],['quant_par(backend, &mut act, &gate_buf, F);','&mut act']]){
 assert.equal(s.split(needle).length,2);
 s=s.replace(needle,needle+'\n            if layer == 35 { mask_single('+act+'); }');
}
s+='\nfn mask_single(act:&mut [Activation]) {\n    let i:usize=std::env::var("CHANNEL").unwrap().parse().unwrap();\n    if i==F {return}\n    for a in act {a.sums[i/32]-=a.q[i] as i32; a.q[i]=0;}\n}\n';
fs.writeFileSync(src,s);
const env={...process.env,RUSTFLAGS:'-C target-feature=+avx2',CARGO_TARGET_DIR:run+'/single-target',FFN_DROP:'36'};
cp.execFileSync('cargo',['build','--offline','--locked','--release','--features','host','--example','workload'],{cwd:dir,env,stdio:'inherit'});
const rows=file=>fs.readFileSync(file,'utf8').split(/\r?\n/).filter(l=>l.startsWith('ROW\t')).slice(0,32).map(l=>l.split('\t')).map(r=>[r[3],r[6],JSON.parse(r[12])]);
const base=rows(run+'/base.log');
const ranks=fs.readFileSync(run+'/channels.csv','utf8').split('\n').filter(l=>l.startsWith('35,'));
for(const id of [9728,...[0,4863].map(k=>+ranks[k].split(',')[2])]){
 const file=run+'/mask'+id+'.log';
 const p=cp.spawnSync(env.CARGO_TARGET_DIR+'/release/examples/workload.exe',[model,'cpu',set,'1'],{cwd:run,env:{...env,CHANNEL:String(id)}});
 fs.writeFileSync(file,p.stdout,{flag:'wx'});fs.writeFileSync(file+'.err',p.stderr);
 assert.equal(p.status,0);const out=rows(file);assert.equal(out.length,32);
 if(id===9728)assert.deepEqual(out,base);
 const first=out.map(([i,stop,a],j)=>{assert.equal(i,base[j][0]);const b=base[j][2];let k=0;while(k<Math.min(a.length,b.length)&&a[k]===b[k])k++;return k===a.length&&k===b.length&&stop===base[j][1]?-1:k});
 console.log(id,first,first.filter(n=>n>=0).length);
}
