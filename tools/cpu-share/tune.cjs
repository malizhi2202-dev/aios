const fs=require('fs'),assert=require('assert/strict');
const from='output/cpu-share/opt',root='output/cpu-share/tune';
assert(!fs.existsSync(root));fs.cpSync(from,root,{recursive:true});
function edit(f,a,b){
 const file=root+'/src/'+f+'.rs',s=fs.readFileSync(file,'utf8');
 assert.equal(s.split(a).length,2,a);fs.writeFileSync(file,s.replace(a,()=>b));
}
// At four or more live positions, charge at least the cost of the first
// step out of the 4-wide kernel. Keep unmodified service proposals.
edit('look','let raw=o.scores[k]-if o.old>0 {200} else {95};','let raw=o.scores[k]-if o.old>0 {200} else if active>=4 {310} else {95};');
// Keep small batches on the original attention implementation, where distributing
// individual heads is cheap. Larger batches have enough KV groups per worker.
const file=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n');
const old=file('output/cpu-share/dev/src/core.rs');
const a=old.indexOf('        let h0 = total_heads * tid / nthreads;'),b=old.indexOf('\n    });\n}',a);
const mark='// Split along the 8 KV heads, not the 32 query heads.';
edit('core',mark,'if count<=8 && !backend_shared {\n'+old.slice(a,b)+'\n            return;\n        }\n        '+mark);
edit('core','    backend.cpu_scope(max_t, &|tid, nthreads| {','    let backend_shared=small_shared();\n    backend.cpu_scope(max_t, &|tid, nthreads| {');
edit('core','// One KV vector is consumed',`#[cfg(feature="host")]
fn small_shared()->bool{
    static FLAG:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *FLAG.get_or_init(||std::env::var("SMALL_SHARE").as_deref()==Ok("1"))
}
#[cfg(not(feature="host"))]
fn small_shared()->bool{false}
// One KV vector is consumed`);
