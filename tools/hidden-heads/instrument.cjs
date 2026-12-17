module.exports=({patch,dir,fs})=>{
 for(const f of ['heads','look'])fs.copyFileSync(__dirname+'/'+f+'.rs',dir+'/src/'+f+'.rs');
 patch('src/core.rs',[['mod kernel;','mod kernel;\n#[cfg(feature="host")] pub mod heads;\n#[cfg(feature="host")] pub mod look;']]);
 const path=dir+'/src/service.rs',s=fs.readFileSync(path,'utf8');
 const init='forecast: forecast::Forecast::default(),';
 require('node:assert/strict').equal(s.split(init).length,3);
 fs.writeFileSync(path,s.replaceAll(init,init+' last_hidden:None,'));
 const fields=['opps','reads','hints','changed','offered','twos','old_hit','new_hit','helped','hurt','pair_hit','copy_ns','head_ns'];
 patch('src/service.rs',[
  ['    forecast: forecast::Forecast,','    forecast: forecast::Forecast, last_hidden:Option<usize>,'],
  ['pub corrections: usize,','pub corrections: usize,\n    '+fields.map(k=>'pub '+k+':'+(k.endsWith('_ns')?'u64':'usize')+',').join(' ')],
  ['let mut counts = [0usize; S];','let mut counts = [0usize; S];\n        #[cfg(feature="host")] let mut attempts=[None; S];'],
  ['                    counts[i] = n;', '                    #[cfg(feature="host")]\n                    if wide {attempts[i]=super::look::propose(backend,r.last_hidden,context,dst,&mut self.stats);}\n                    counts[i] = n;'],
  ['            let mut done = false;',[
   '            r.last_hidden=None;',
   '            #[cfg(feature="host")]',
   '            if let Some(a)=attempts[i]{',
   '                assert!(sources[i]==Proposal::Forecast && counts[i]>=a.used);',
   '                let first=ids[heads[head]+1]==picks[head];',
   '                let orig=a.before[0]==picks[head];',
   '                self.stats.new_hit+=usize::from(first);',
   '                self.stats.old_hit+=usize::from(orig);',
   '                self.stats.helped+=usize::from(first&&!orig);',
   '                self.stats.hurt+=usize::from(!first&&orig);',
   '                self.stats.pair_hit+=usize::from(a.used>=2 && first && ids[heads[head]+2]==picks[head+1]);',
   '            }',
   '            let mut done = false;'].join('\n')],
  ['                let id = picks[j];','                r.last_hidden=Some(heads[j]);\n                let id = picks[j];']
 ]);
 const at='            let before = (',mark='            let micros = start.elapsed().as_micros();';
 const counters='['+['proposed','accepted',...fields].map(f=>'s.stats.'+f+' as u64').join(',')+',rt.stats.projection_bytes,rt.stats.tiled_projection_bytes]';
 patch('examples/workload.rs',[
  ['        for batch in 0..=11 {','        let last=if round==0{11}else{33};\n        for batch in 0..=last {'],
  ['let repeat = batch == 11;', 'let repeat = batch == last;'],
  ['                        r.batch + 1 == batch','                        (if round==0{r.batch}else{r.id})+1 == batch'],
  [at,'            let start_counts='+counters+';\n'+at],
  [mark,mark+'\n            let after='+counters+';\n            let delta:Vec<_>=after.iter().zip(start_counts).map(|(x,y)|x-y).collect();\n            logs.push(format!("TRACE {round} {batch} {delta:?}"));'],
  ['    let policy = match mode {','    assert_eq!(mode,"tensor");\n    aios_inference::look::init();\n    let policy = match mode {']
 ]);
};
