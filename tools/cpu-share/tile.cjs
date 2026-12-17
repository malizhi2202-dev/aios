// Try reusing packed Q6 weights in the per-core cache. Keep the tuned four-row
// dot-product loop and stream one small vocabulary tile across all output heads.
const fs=require('node:fs'),assert=require('node:assert/strict');
const root='output/cpu-share/';
assert(!fs.existsSync(root+'tile'));
fs.cpSync(root+'elastic',root+'tile',{recursive:true});
const file=root+'tile/src/host/transposed.rs';
let s=fs.readFileSync(file,'utf8');
const begin=s.lastIndexOf('#[target_feature',s.indexOf('unsafe fn pick_q6_wide(')),end=s.indexOf('pub(super) fn shared_pick_supported',begin);
assert(begin>0&&end>begin);
s=s.slice(0,begin)+s.slice(end);
const old='    let Transposed::Q6{blocks,rows,nb}=mat else{unreachable!()};\n    unsafe{pick_q6_wide(blocks,*nb,*rows,g0,g1,act,best)}';
assert.equal(s.split(old).length,2);
s=s.replace(old,`    // Four adjacent groups occupy about 134 KiB of packed weights. Use an
    // ascending vocabulary order and preserve one best score per request.
    for lo in (g0..g1).step_by(4){
        let hi=(lo+4).min(g1);
        for (x,out) in act.chunks(8).zip(best.chunks_exact_mut(8)){
            run_pick_groups_avx512(mat,lo,hi,x,out.try_into().unwrap());
        }
    }`);
fs.writeFileSync(file,s);
