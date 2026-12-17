const fs=require('fs'),assert=require('assert/strict');
const root='output/cpu-share/elastic/';
function patch(file,fn){
 const location=root+file;
 let code=fs.readFileSync(location,'utf8').replaceAll('\r\n','\n');
 function change(a,b){assert.equal(code.split(a).length,2,a);code=code.replace(a,()=>b);}
 fn(change,code);
 fs.writeFileSync(location,code);
}
patch('src/host/mod.rs',(r,s)=>{
 const start=s.indexOf('        let result=cpu.shared_pick(act,t);');
 const end=s.indexOf('        Some(result)',start);
 assert(start>0&&end>start);
 r(s.slice(start,end),`
        let result=if self.audit_tiles {
            let mut ref_ids=[151645;64];
            let mut run_old=|cpu:&mut cpu::Pool|{
                let start=Instant::now();
                for (i,chunk) in act.chunks(8).enumerate(){
                    let old=cpu.run_pick_transposed(chunk,t);
                    ref_ids[i*8..][..chunk.len()].copy_from_slice(&old[..chunk.len()]);
                }
                start.elapsed().as_nanos()
            };
            let odd=self.shared_calls%2!=0;
            let mut prior=if odd{run_old(cpu)}else{0};
            let now=Instant::now();
            let picks=cpu.shared_pick(act,t);
            let elapsed=now.elapsed().as_nanos();
            if !odd{prior=run_old(cpu);}
            assert_eq!(&picks[..act.len()],&ref_ids[..act.len()]);
            eprintln!("TILE_USING_NS {} {} {} {}",act.len(),odd,prior,elapsed);
            picks
        }else{cpu.shared_pick(act,t)};
        self.stats.cpu_rows+=act.len()*VOCAB;
        self.stats.choices[4]+=1;
        self.shared_heads+=act.len();self.shared_calls+=1;
        self.tile_passes_saved+=act.len().div_ceil(8)-1;
`);
});
patch('src/core.rs',(r,s)=>{
 const start=s.indexOf('            if heads.len()>8 {');
 const end=s.indexOf('            for (chunk, output)',start);
 assert(start>0&&end>start);
 r(s.slice(start,end),`            if heads.len()>8 {
                // Preserve x for the generic picker if this backend has no shared tiles.
                for (slot,&i) in heads.iter().enumerate(){
                    let v=&mut hidden[slot*H..][..H];
                    v.copy_from_slice(&x[i*H..][..H]);
                    head_activation(data,v,&mut act[slot]);
                }
                if let Some(picks)=backend.wide_pick(data,&act[..heads.len()]){return picks;}
            }
`);
});
