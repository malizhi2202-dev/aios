const fs=require('fs'),path=require('path'),assert=require('assert/strict');
const run=process.argv[2]||'cpu-chain';
assert(/^[\w-]+$/.test(run));
const dir='output/'+run+'/bench-src';
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n');
const source=name=>read(__dirname+'/'+name).trim();
const edit=(file,changes)=>{
 let s=read(file);
 for(const [a,b] of changes){assert.equal(s.split(a).length,2,a);s=s.replace(a,()=>b)}
 fs.writeFileSync(file,s);
};
assert(fs.existsSync(dir+'/src/cost_table.rs'));
const look=dir+'/src/look.rs';
edit(look,[['    if !ARM.load(Ordering::Relaxed){return false;}','    // Both arms retain the original hidden predictor.']]);
fs.appendFileSync(look,'\n'+source('chain.rs')+'\n');
const schedule=read('tools/hidden-backends/schedule.rs').trim();
const brace=schedule.indexOf('    let width:usize');
assert(brace>0);
const dispatch=schedule.slice(0,brace)+'    if !wide && super::look::chain_on(){\n'+source('select.rs')+'\n    }else{\n'+schedule.slice(brace)+'\n}';
edit(dir+'/src/service.rs',[
 [schedule,dispatch],
 ['    pub opps:usize,','    pub active_steps:[usize;9],\n    pub opps:usize,'],
 ['        self.stats.evaluated_positions += n;','        if !wide && active<=8 {self.stats.active_steps[active]+=1;}\n        self.stats.evaluated_positions += n;']
]);
const paired=dir+'/examples/paired.rs';
edit(paired,[
 ['let last=if round==0{11}else{33};',[
 'let reverse=usize::from(std::env::var_os("REVERSE_ORDER").is_some());',
 '        let width=if round==0{0}else{1usize<<(round-1)};',
 '        let last=if round==0{11}else{32/width+1};'].join('\n')],
 ['if round==0{r.batch}else{r.id}','if round==0{r.batch}else{r.id/width}'],
 ['for arm in [first,1-first] {','let first=if round<=1{first}else{batch%2};\n            let first=first ^ reverse;\n            for arm in [first,1-first] {'],
 ['let start_counts=','let initial=s.stats.active_steps;\n            let start_counts='],
 ['logs.push(format!("TRACE {round} {batch} {delta:?}"));',[
 'logs.push(format!("TRACE {round} {batch} {delta:?}"));',
 '            let changes:Vec<usize>=s.stats.active_steps.iter().zip(initial).map(|(x,y)|x-y).collect();',
 '            logs.push(format!("LIVE {round} {batch} {changes:?}"));'].join('\n')],
 ['        println!("{}", logs.join("\\n"));',[
 '        let stage=if reverse==1{"reverse"}else{"first"};',
 '        let text=logs.join("\\n");',
 '        let mut f=std::fs::OpenOptions::new().write(true).create_new(true).open(format!("{stage}-{round}.txt")).unwrap();',
 '        std::io::Write::write_all(&mut f,text.as_bytes()).unwrap();',
 '        println!("{text}");'].join('\n')],
 ['    for round in 0..2 {','    assert_eq!(std::env::var("HEAD_MODE").unwrap(),"adaptive");\n    for round in [1,2,3,4,0] {']
]);
const iso=dir+'/examples/isolation.rs';
fs.copyFileSync('tools/hidden-backends/isolation.rs',iso);
edit(iso,[['    aios_inference::look::init();','    aios_inference::look::init();\n    aios_inference::look::switch(std::env::var_os("CHAIN").is_some());']]);
console.log('Prepared 0015 and whole-chain comparison at',dir);
