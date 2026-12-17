// New high-concurrency grid. The scheduler and model library are byte-identical
// to the 0018 source. Only change the planned cells in the load executable.
const fs=require('node:fs'),assert=require('node:assert/strict'),crypto=require('node:crypto');
const run=process.argv[2]||'cpu-load-high',base='output/cpu-load/';
assert(/^[\w-]+$/.test(run));
const root='output/'+run+'/';
fs.mkdirSync(root);
const sha=f=>crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r\n','\n');
const rows=read(base+'frozen.txt').trim().split('\n').map(l=>l.split('  '));
for(const [h,f] of rows){
 if(!f.startsWith(base)||f.startsWith(base+'target/'))continue;
 assert.equal(sha(f),h);
 const out=root+f.slice(base.length);fs.mkdirSync(require('path').dirname(out),{recursive:true});fs.copyFileSync(f,out);
}
for(const f of ['width.err','width-build.log'])fs.copyFileSync(base+f,root+f);
const file=root+'bench-src/examples/load.rs';
const s=read(file);
const begin=s.indexOf('    for c in [8,12,16]{'),end=s.indexOf('    jobs\n}',begin);
assert(begin>0&&end>begin);
const grid=`    // Compare identical 96-request streams, including constrained reference cells.
    for (c,w) in [(24,48),(32,64),(48,64)]{
        jobs.push(Job{c,w:c,d:7,priced:true,n:96});
        for d in [1,3,7]{
            jobs.push(Job{c,w,d,priced:false,n:96});
        }
    }
    jobs.insert(1,Job{c:8,w:8,d:7,priced:true,n:96});
    jobs.insert(8,Job{c:64,w:64,d:7,priced:true,n:96});
`;
fs.writeFileSync(file,s.slice(0,begin)+grid+s.slice(end));
fs.writeFileSync(root+'high.txt','0018 frozen source, high load plan only\n');
