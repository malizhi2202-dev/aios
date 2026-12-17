const fs=require('node:fs'),cp=require('node:child_process'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve('output',process.argv[2]||'tensor-branch'),dir=root+'/engine';
assert.equal(path.dirname(root),path.resolve('output'));
fs.mkdirSync(root);fs.mkdirSync(dir);
for(const f of ['src','examples','Cargo.toml','Cargo.lock'])fs.cpSync('aios-inference/'+f,dir+'/'+f,{recursive:true});
function patch(file,changes){
 const name=dir+'/'+file;
 let s=fs.readFileSync(name,'utf8').replaceAll('\r\n','\n');
 for(const [a,b] of changes){assert.equal(s.split(a).length,2,a);s=s.replace(a,()=>b)}
 fs.writeFileSync(name,s)
}
function fragment(name){return fs.readFileSync(__dirname+'/'+name+'.rs','utf8').trim()+'\n'}
patch('src/core.rs',[
 ['pub(crate) template: bool,','pub(crate) template: bool,\n    pub(crate) sibling: Option<u16>,'],
 ['self.pages[i / PAGE] as usize * PAGE + i % PAGE','if i==self.pos {if let Some(slot)=self.sibling{return slot as usize;}}\n        self.pages[i / PAGE] as usize * PAGE + i % PAGE'],
 ['    fn prefill(\n','    fn short_probe(&mut self,_id:u32,_p:Position,_freq:&[f32;64])->u32{unreachable!()}\n    fn prefill(\n']
]);
patch('src/forecast.rs',[['impl Forecast {','impl Forecast {\n'+fragment('sibling')]]);
const startLoop='for (i, (s, (take, head, end, stop))) in self.slots.iter_mut().zip(plans).enumerate() {';
patch('src/service.rs',[
 ['pub corrections: usize,','pub corrections: usize,\n    pub trials:usize, pub short_hit:usize, pub primary_hit:usize, pub distinct_hit:usize, pub branches:usize, pub branch_hit:usize,'],
 ['pub speculative: bool,','pub speculative: bool,\n    pub experiment:u8,'],
 ['speculative: true,','speculative: true,experiment:1,'],
 ['pages: r.map,\n                    template,','pages: r.map,\n                    template, sibling:None,'],
 ['        if self.stats.forwards == 1 {',fragment('propose')+'let mut replay=None;\n        if self.stats.forwards == 1 {'],
 [startLoop,fragment('verify')+startLoop],
 ['                r.used += 1;\n            }\n            self.pool.publish','                if replay!=Some(i){r.used += 1;}\n            }\n            self.pool.publish'],
 // A sibling hit carries a two-token replay on the next pass. Keep
 // letting that decoder fill the spare columns without adding a tile.
 ['        if allow_rich\n            && self.speculative','        let recovering=wide && active==1 && required==2 && self.experiment>=2 && self.slots.iter().flatten().any(|r| r.len>r.prompt_len && r.len-r.used==2);\n        if allow_rich\n            && self.speculative'],
 ['&& required == active\n            && counts.iter()', '&& (required == active || recovering)\n            && counts.iter()'],
 ['forecast::scratch(forecast_cap, active, rank, self.stats.steps)','forecast::scratch(forecast_cap-usize::from(recovering), active, rank, self.stats.steps)']
]);
patch('src/host/graphs.rs',[
 ['exec: [Cell<Handle>; 192],','exec: [Cell<Handle>; 193],'],
 ['    pub(super) fn forward(\n        &self,\n        b: usize,','    pub(super) fn forward(\n        &self,\n        b: usize, partial:bool,'],
 ['let slot = &self.exec[b - 1];','if partial{assert_eq!(b,1)}\n        let slot = &self.exec[if partial{192}else{b-1}];']
]);
patch('src/host/resident.rs',[
 ['self.compute(d, Inputs::Hidden(x), positions, freq, &[])?','self.compute(d, Inputs::Hidden(x), positions, freq, &[],false)?'],
 ['self.compute(d, Inputs::Hidden(x), positions, freq, heads)?','self.compute(d, Inputs::Hidden(x), positions, freq, heads,false)?'],
 ['self.compute(d, Inputs::Tokens(input_ids), positions, freq, heads)?','self.compute(d, Inputs::Tokens(input_ids), positions, freq, heads,false)?'],
 ['    fn compute(\n','    pub(in crate::host) fn short(&self,d:&Device,id:u32,pos:Position,freq:&[f32;64])->Result<u32,String>{\n        let tensor=self.tensor.as_ref().unwrap();\n        let (hidden,indices)=self.compute(d,Inputs::Tokens(&[id]),&[pos],freq,&[0],true)?;\n        tensor.gather_packed(d,hidden,indices,1)?;\n        let mut ids=[0];self.compact_head(d,tensor,&mut ids)?;Ok(ids[0])\n    }\n    fn compute(\n'],
 ['heads: &[usize],\n    ) -> Result<(u64, u64), String>','heads: &[usize], partial:bool,\n    ) -> Result<(u64, u64), String>'],
 ['for (layer, start, six, gate, down) in layers() {\n                let w = self.weights','for (layer, start, six, gate, down) in layers() {\n                if partial && (12..30).contains(&layer){continue}\n                let w = self.weights'],
 ['graphs.forward(b, layers_forward)?','graphs.forward(b,partial, layers_forward)?'],
 ['    head_bytes: u64,','    draft_bytes: u64,\n    head_bytes: u64,'],
 ['            head_bytes: 0,','            draft_bytes: 0,\n            head_bytes: 0,'],
 ['            let size = size_for(c, r, is6, format);','            let size = size_for(c, r, is6, format);\n            if offset==EMB || offset<layers().nth(12).unwrap().1 || offset>=layers().nth(30).unwrap().1 {t.draft_bytes+=size as u64;}'],
 ['    pub fn weight_bytes(&self) -> usize {','    pub(in crate::host) fn draft_bytes(&self)->u64{self.tensor.as_ref().unwrap().draft_bytes}\n    pub fn weight_bytes(&self) -> usize {']
]);
patch('src/host/mod.rs',[
 ['pub tiled_projection_bytes: u64,','pub tiled_projection_bytes: u64,\n    pub draft_ns:u64,pub draft_bytes:u64,'],
 ['    fn prefill(\n','    fn short_probe(&mut self,id:u32,p:crate::Position,freq:&[f32;64])->u32{\n        assert!(matches!(self.policy,Policy::Tensor));\n        let r=self.resident.as_ref().unwrap();\n        let now=Instant::now();\n        let token=r.short(self.device.as_ref().unwrap(),id,p,freq).expect("partial draft");\n        self.stats.draft_ns+=now.elapsed().as_nanos() as u64;\n        self.stats.draft_bytes+=r.draft_bytes();token\n    }\n    fn prefill(\n']
]);
const at='            let before = (';
const mark='            let micros = start.elapsed().as_micros();';
const counters='[s.stats.proposed as u64,s.stats.accepted as u64,s.stats.trials as u64,s.stats.short_hit as u64,s.stats.primary_hit as u64,s.stats.distinct_hit as u64,s.stats.branches as u64,s.stats.branch_hit as u64,rt.stats.draft_ns,rt.stats.draft_bytes,rt.stats.projection_bytes,rt.stats.tiled_projection_bytes]';
patch('examples/workload.rs',[
 ['        for batch in 0..=11 {','        let method=env::var("SPEC_TEST").unwrap();\n        s.experiment=match method.as_str(){"greedy"=>0,"base"=>1,"branch"=>2,"short"=>3,"tree"=>4,_=>panic!()};\n        s.speculative=s.experiment!=0;\n        let last=if round==0{11}else{33};\n        for batch in 0..=last {'],
 ['let repeat = batch == 11;', 'let repeat = batch == last;'],
 ['                        r.batch + 1 == batch','                        (if round==0{r.batch}else{r.id})+1 == batch'],
 [at,'            let start_counts='+counters+';\n'+at],
 [mark,mark+'\n            let after='+counters+';\n            let delta:Vec<_>=after.iter().zip(start_counts).map(|(x,y)|x-y).collect();\n            logs.push(format!("TRACE {round} {batch} {delta:?}"));'],
 ['    let policy = match mode {','    assert_eq!(mode,"tensor");\n    let policy = match mode {']
]);
cp.execFileSync('cargo',['build','--release','--locked','--offline','--features','host','--example','workload'],{
 cwd:dir,stdio:'inherit',env:{...process.env,CARGO_TARGET_DIR:root+'/target',RUSTFLAGS:'-C target-cpu=native'}});
fs.copyFileSync(root+'/target/release/examples/workload.exe',root+'/bench.exe',fs.constants.COPYFILE_EXCL);
