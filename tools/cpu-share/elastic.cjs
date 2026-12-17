// When several streams have almost the same remaining budget, guessing ahead
// on one rarely shortens the batch. Do not penalize genuinely mixed batches.
const fs=require('fs'),assert=require('assert/strict'),root='output/cpu-share/';
assert(!fs.existsSync(root+'elastic'));
fs.cpSync(root+'tune',root+'elastic',{recursive:true});
const read=f=>fs.readFileSync(root+f,'utf8').replaceAll('\r\n','\n');
const f='elastic/src/service.rs';
let code=read(f);
function change(a,b){assert.equal(code.split(a).length,2,a);code=code.replace(a,()=>b);}
change('if self.depth>0 && used<=width && (used<width || counts.iter().any(|&v|v>0)) {',`
let narrow=width<=8;
let aligned=narrow && active>=3 && {
    let (lo,hi)=self.slots.iter().flatten().map(|r|r.limit-r.len)
        .fold((usize::MAX,0),|(lo,hi),v|(lo.min(v),hi.max(v)));
    hi-lo<=width
};
if self.depth>0 && !aligned && used<=width && (used<width || counts.iter().any(|&v|v>0)) {`);
change('if active>=4{1}else{self.depth},self.priced','if !narrow && active>=4{1}else{self.depth},self.priced');
// At small concurrency keep the main CPU prefill quotas. The wide
// CPU service retains its work-conserving policy and larger KV pool.
change('WIDTH == 64 && active >= B','WIDTH == 64 && active >= B && self.decode_cap>B');
fs.writeFileSync(root+f,code);
const look=read('elastic/src/look.rs').replace('else if active>=4 {310}','else if active>=4 && width>8 {310}');
assert(look.includes('width>8 {310}'));fs.writeFileSync(root+'elastic/src/look.rs',look);
