const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const name=process.argv[2]||'cpu-load';
assert(/^[\w-]+$/.test(name));
const root='output/'+name,orig='output/cpu-chain/',src=root+'/bench-src/';
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n');
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const record='docs/benchmark/inference-sets/records/0017-cpu-chain/';
const hashes=new Map(read(record+'sha256.txt').trim().split('\n').map(l=>l.split('  ').reverse()));
assert.equal(sha(record+'frozen.txt'),hashes.get(record+'frozen.txt'));
const files=read(record+'frozen.txt').trim().split('\n').map(l=>l.split('  ')).filter(([,f])=>f.startsWith(orig+'bench-src/')||[orig+'heads.bin',orig+'tails.bin'].includes(f));
fs.mkdirSync(root);
for(const [hash,f] of files){
 assert.equal(sha(f),hash,f);
 const dst=f.replace(orig,root+'/');fs.mkdirSync(require('path').dirname(dst),{recursive:true});fs.copyFileSync(f,dst);
}
function edit(f,cb){
 const path=src+'src/'+f+'.rs';
 let s=read(path);
 function replace(a,b){assert.equal(s.split(a).length,2,a);s=s.replace(a,()=>b)}
 cb(replace,s);fs.writeFileSync(path,s);
}
edit('host/mod',r=>r('fn allocate_state<const','pub fn allocate_state<const'));
edit('core',(r,s)=>{
 const start=s.indexOf(') -> [u32; B]',s.indexOf('fn forward_and_pick_wide(')),end=s.indexOf('    fn pick(',start);
 const old=s.slice(start,end);
 const prefix=old.slice(0,old.indexOf('        if heads.is_empty()')).replace('[u32; B]','[u32; 64]').replace('heads.len() <= B','heads.len() <= count');
 // Keep the original eight-head exact vocabulary picker.
 const pick=old.slice(old.indexOf('        if heads.is_empty()')).replace('        backend.snapshot(&x,heads);\n','');
 r(old,prefix+`
        let mut result = [151645;64];
        if !heads.is_empty() {
            backend.snapshot(&x,heads);
            for (chunk, output) in heads.chunks(B).zip(result.chunks_mut(B)) {
                let picks=self.chunk_pick(backend,data,&mut x,chunk);
                output.copy_from_slice(&picks);
            }
        }
        result
    }
    #[cfg(feature="host")]
    fn chunk_pick(&mut self,backend:&mut impl Projector,data:&[u8],x:&mut [f32],heads:&[usize])->[u32;B] {
`+pick);
});
edit('service',r=>{
 r('    fn init(\n',`    #[cfg(feature="host")]
    pub fn cpu_load(engine:&'a mut ModelState<N>,data:&'a [u8],limit:usize)->Self{
        assert!(limit<=64 && limit>0 && N>=limit*CTX && N/PAGE<=CAP);
        Self::init(engine,data,limit,N/PAGE)
    }
    fn init(\n`);
 r('prefills > 0 && backend.cpu_prefill_width() > B','(prefills > 0 || active > B || self.decode_cap > B) && backend.cpu_prefill_width() > B');
 r('    pub speculative: bool,','    pub decode_cap:usize,\n    pub speculative: bool,');
 r('            speculative: true,','            decode_cap:B,\n            speculative: true,');
 r('WIDTH == 64 && active == B','WIDTH == 64 && active >= B');
 r('picks[..B].copy_from_slice(&self.engine.forward_and_pick_wide','picks[..64].copy_from_slice(&self.engine.forward_and_pick_wide');
 r('B.saturating_sub(required_heads)','self.decode_cap.max(active).saturating_sub(required_heads)');
});
const width=read('tools/cpu-chain/width.rs').replace('server_state','allocate_state').replace('server_state()','allocate_state::<8192>()')
 .replace('Service::new(&mut state,model.bytes())','Service::<8192,64,2048>::cpu_load(&mut state,model.bytes(),n)')
 .replace('[3,1,2,3,4,5,6,7,8,8,7,6,5,4,3,2,1]','[8,8,9,10,12,14,16,17,20,24,25,28,32,40,48,56,64,64,56,48,40,32,28,25,24,20,17,16,14,12,10,9,8]')
 .replace('samples.len()>=16','samples.len()>=8');
fs.writeFileSync(src+'examples/width.rs',width);
