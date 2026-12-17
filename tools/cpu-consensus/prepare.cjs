const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const name=process.argv[2]||'cpu-consensus';
assert(/^[\w-]+$/.test(name));
const root='output/'+name,original='output/hidden-backends-v1',src=root+'/bench-src';
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n');
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const hashes=new Map(read('docs/benchmark/inference-sets/records/0015-hidden-backends/sha256.txt').trim().split('\n').map(l=>l.split('  ').reverse()));
const verify=f=>assert.equal(sha(f),hashes.get(f),f);
for(const f of ['heads.bin','tails.bin'])verify(original+'/'+f);
const orig=original+'/paired-src/';
for(const fn of fs.readdirSync(orig,{recursive:true})){
 const f=orig+fn.replaceAll('\\','/');
 if(!fs.statSync(f).isFile())continue;
 if(hashes.has(f))verify(f);else {
  const ref=f.replace('/paired-src/','/bench-src/');verify(ref);assert.equal(sha(f),sha(ref),f);
 }
}
fs.mkdirSync(root);fs.cpSync(orig,src,{recursive:true});
for(const f of ['heads.bin','tails.bin'])fs.copyFileSync(original+'/'+f,root+'/'+f);
function patch(file,changes){
 let s=read(file);
 for(const [a,b] of changes){assert.equal(s.split(a).length,2,a);s=s.replace(a,()=>b)}
 fs.writeFileSync(file,s);
}
patch(src+'/src/look.rs',[
 ['    if !ARM.load(Ordering::Relaxed){return false;}','    // Both arms use the 0015 adaptive predictor.'],
 ['    pub used: usize,','    pub used: usize,\n    pub vote: bool,'],
 ['        let mut best = (usize::MAX, 0);',[
  '        let mut best = (usize::MAX, 0);',
  '        let active = old > 0 && ARM.load(Ordering::Relaxed);',
  '        let mut peers = Peers::default();'].join('\n')],
 ['            if distance < best.0 {','            if active {peers.push(distance,bank.records[id][1]);}\n            if distance < best.0 {'],
 ['        let next = &bank.records[best.1][1..=bound];',[
  '        let vote = bound == 0 && active && peers.supports(dst[0]);',
  '        let bound = if vote {1} else {bound};',
  '        let next = &bank.records[best.1][1..=bound];'].join('\n')],
 ['Some(Attempt { before, used })','Some(Attempt { before, used, vote })'],
]);
fs.appendFileSync(src+'/src/look.rs','\n'+read(__dirname+'/vote.rs'));
patch(src+'/src/service.rs',[
 ['    pub opps:usize,','    pub vote_tries:usize, pub vote_won:usize, pub vote_lost:usize,\n    pub opps:usize,'],
 ['                r.look_misses=if first{0}else{r.look_misses.saturating_add(1)};',[
 '                if a.vote {',
 '                    self.stats.vote_tries+=1;',
 '                    self.stats.vote_won+=usize::from(first);',
 '                    self.stats.vote_lost+=usize::from(orig);',
 '                } else {r.look_misses=if first{0}else{r.look_misses.saturating_add(1)};}'].join('\n')]
]);
const paired=src+'/examples/paired.rs';
patch(paired,[
 ['let last=if round==0{11}else{33};','let last=if round==0{11}else{33};\n        let reverse=usize::from(std::env::var_os("REVERSE_ORDER").is_some());'],
 ['for arm in [first,1-first] {','let first=first ^ reverse;\n            for arm in [first,1-first] {'],
 ['let start_counts=', 'let vote_start=(s.stats.vote_tries,s.stats.vote_won,s.stats.vote_lost);\n            let start_counts='],
 ['logs.push(format!("TRACE {round} {batch} {delta:?}"));',[
 'logs.push(format!("TRACE {round} {batch} {delta:?}"));',
 '            logs.push(format!("VOTE {round} {batch} {} {} {}",s.stats.vote_tries-vote_start.0,s.stats.vote_won-vote_start.1,s.stats.vote_lost-vote_start.2));'].join('\n')],
 ['    assert_eq!(mode,"cpu");','    assert_eq!(mode,"cpu");\n    assert_eq!(std::env::var("HEAD_MODE").unwrap(),"adaptive");'],
]);
const iso=src+'/examples/isolation.rs';
fs.copyFileSync('tools/hidden-backends/isolation.rs',iso);
patch(iso,[['    aios_inference::look::init();','    aios_inference::look::init();\n    aios_inference::look::switch(std::env::var_os("VOTE").is_some());']]);
console.log('Verified and adapted 0015 pair source',root);
