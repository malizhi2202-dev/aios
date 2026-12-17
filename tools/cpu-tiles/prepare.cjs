const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const old='output/cpu-route/',root='output/cpu-tiles/',src=root+'tiles';
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n');
const frozen=read(old+'fresh/frozen.txt');
assert.equal(frozen,read('docs/benchmark/inference-sets/records/0024-cpu-route/fresh/frozen.txt'));
for(const line of frozen.trim().split('\n')){
 const [h,f]=line.split('  ');
 if(f.startsWith('output/'))assert.equal(crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex'),h,f);
}
fs.mkdirSync(root);
fs.cpSync(old+'route',src,{recursive:true});
for(const f of ['heads.bin','tails.bin'])fs.copyFileSync(old+f,root+f);
function once(s,a,b){assert.equal(s.split(a).length,2,a);return s.replace(a,()=>b);}
function patch(f,fn){
 const p=src+'/'+f,s=read(p);const z=fn(s);assert.notEqual(z,s);fs.writeFileSync(p,z);
}
patch('src/host/transposed.rs',s=>{
 s=once(s,'    if w==0{unsafe{q4_group_wide(group,a,dst)};return;}',
 '    if w==38{return unsafe{paired_tile::<6>(group,a,dst)}}\n    if w==40{return unsafe{paired_tile::<8>(group,a,dst)}}\n    if w==0{unsafe{q4_group_wide(group,a,dst)};return;}');
 return [s,require('./bank.cjs'),...['pair.rs','policy.rs','test.rs'].map(k=>read(__dirname+'/'+k))].join('\n');
});
patch('src/host/cpu.rs',s=>{
 const a=s.indexOf('    pub(super) fn run_transposed(');
 const b=s.indexOf('pub(super) fn shared_pick(',a);
 assert(a>0&&b>a);
 let x=s.slice(a,b);
 x=once(x,'        let groups = mat.groups();','        let session=super::transposed::Session::start(&[mat],act.len(),0);\n        let code=session.codes[0];\n        let groups = mat.groups();');
 x=once(x,'        let total_groups:', '        let session=super::transposed::Session::start(&matrices,batch,1);\n        let codes=session.codes;\n        let total_groups:');
 x=once(x,'        let groups = gate.groups();','        let session=super::transposed::Session::start(&[gate,up],act.len(),2);\n        let code=session.codes[0];\n        let groups = gate.groups();');
 x=x.replaceAll('super::transposed::run_groups(','super::transposed::dispatch(').replaceAll('super::transposed::run_swiglu_groups(','super::transposed::dispatch_pair(')
 .replace(/(dispatch\(mat, .*?, rows)\);/g,'$1,code);')
 .replace(/(dispatch_pair\(gate, .*?, out(?:_slice)?)\);/g,'$1,code);');
 x=once(x,'                        mat.rows(),','                        mat.rows(),codes.get(k).copied().unwrap_or(0),');
 return s.slice(0,a)+x+s.slice(b);
});
patch('src/host/mod.rs',s=>s+'\npub fn reset_policy(){transposed::reset_stats();}\npub fn policy_stats(){transposed::print_stats();}\n');
patch('examples/paired_cpu.rs',s=>once(once(s,'  let start=Instant::now();','  aios_inference::host::reset_policy();\n  let start=Instant::now();'),'  let st=&s.stats;\n  let mut log','  aios_inference::host::policy_stats();\n  let st=&s.stats;\n  let mut log'));
patch('src/host/generic.rs',s=>{
 s=once(s,'const MAX_B: usize = 8;', 'const MAX_B: usize = 64;');
 s=once(s,'while active.len() + newly.len() < 8','while active.len() + newly.len() < limit');
 const a=s.indexOf('    fn forward_streams_step(');
 assert(a>0);
 let x=s.slice(a);
 x=once(x,'debug_assert!((1..=8).contains(&batch));','assert!((1..=64).contains(&batch));');
 x=once(x,'let n_req = prompts.len();','let limit:usize=std::env::var("GGUF_SLOTS").unwrap_or_else(|_|"8".to_owned()).parse().unwrap();assert!((1..=64).contains(&limit));\n        let n_req = prompts.len();');
 x=once(x,'let picks = self.pool.run_pick_transposed(&acts[..batch], t_emb);\n            return Ok(picks[..batch].to_vec());','let mut ids=Vec::with_capacity(batch);\n            for group in acts[..batch].chunks(8){let picks=self.pool.run_pick_transposed(group,t_emb);ids.extend_from_slice(&picks[..group.len()]);}\n            return Ok(ids);');
 x=x.replace(/let limit:usize=std::env::var\("GGUF_SLOTS"\).*?;assert!\(\(1\.\.=64\)\.contains\(&limit\)\);/,'let limit=TRACE.with(|t|t.borrow().as_ref().map_or(8,|x|x.0));');
 assert(!x.includes('GGUF_SLOTS'));
 x=x.replace('newly.push((id, 0));','mark(id);newly.push((id, 0));').replaceAll('outputs[id].push(first);','outputs[id].push(first);mark(id);').replaceAll('outputs[id].push(tok);','outputs[id].push(tok);mark(id);');
 return s.slice(0,a)+x+'\n'+read(__dirname+'/trace.rs');
});
fs.copyFileSync(__dirname+'/transfer.rs',src+'/examples/transfer.rs');
