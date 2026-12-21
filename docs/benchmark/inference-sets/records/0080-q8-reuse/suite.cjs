const fs=require('node:fs'), assert=require('node:assert/strict'), {execFileSync}=require('node:child_process');
const root=__dirname+'/', bank=root+'../../';
const read=f=>fs.readFileSync(f,'utf8').trimEnd().split(/\r?\n/);
const normalize=q=>q.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]/gu,'');
const seen=new Set();
for(const name of fs.readdirSync(bank).filter(f=>/^\d{4}-.*\.tsv$/.test(f)&&Number(f.slice(0,4))<80)){
 for(const l of read(bank+name).slice(1))seen.add(normalize(l.split('\t').at(-1)));
}
for(const p of ['../0069-q8-mixed/mixed.tsv','../0071-q8-phase/mixed.tsv','../0072-q8-length/mixed.tsv','../0073-q8-draft/mixed.tsv','../0074-q8-moe/mixed.tsv','../0075-q8-hits/mixed.tsv','../0076-q8-slots/mixed.tsv','../0077-q8-stage/mixed.tsv','../0078-q8-timing/mixed.tsv','../0079-q8-undo/mixed.tsv']){
 for(const l of read(root+p).slice(1))seen.add(normalize(l.split('\t').at(-1)));
}

const [head,...input]=read(bank+'0080-reuse80.tsv');
assert.equal(input.length,32);
const rows=input.map((l,i)=>{
 const a=l.split('\t');assert.equal(a.length,7);assert.equal(+a[1],i);
 a[3]=a[4]==='long'?'32':'16';
 assert.ok(a[6]&&Buffer.byteLength(a[6])<=128,a[6]);
 const key=normalize(a[6]);assert.ok(!seen.has(key),a[6]);seen.add(key);
 return a.join('\t');
});

fs.writeFileSync(root+'mixed.tsv',[head,...rows].join('\n')+'\n',{flag:'wx'});
const tags=["q8-k42s96-mixed-off1","q8-k42us96-mixed-skip1","q8-k42rs96-mixed-recycle1","q8-k42xs96-mixed-quad1","q8-k42xs96-mixed-quad2","q8-k42rs96-mixed-recycle2","q8-k42us96-mixed-skip2","q8-k42s96-mixed-off2"];
for(const [i,tag] of tags.entries()){
 execFileSync(process.execPath,[root+'run.cjs',tag],{stdio:'inherit'});
 const group=JSON.parse(execFileSync(process.execPath,[root+'check.cjs',...tags.slice(0,i+1)],{encoding:'utf8',maxBuffer:8<<20}));
 fs.writeFileSync(root+'round'+(i+1)+'.json',JSON.stringify(group,null,2)+'\n',{flag:'wx'});
 const r=group.at(-1);
 console.log({tag,decode:r.decode,gen:r.gen,cpu:r.cpu,misses:r.misses});
}
