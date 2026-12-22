// Separately audit interrupted runs. Never add a synthetic exit code or mix
// their throughput with finished runs.
const fs=require('node:fs'),assert=require('node:assert/strict');
function read(name){
 const lines=fs.readFileSync(__dirname+'/'+name+'.txt','utf8').trim().split(/\r?\n/);
 const select=k=>lines.filter(l=>l.startsWith(k+'='));
 const done=select('done').map(l=>l.replace(/ ttft=.* tokens=/,' '));
 const req=select('request');
 const waves=select('wave');
 const sum=k=>waves.reduce((total,l)=>total+Number(l.match(new RegExp('\\b'+k+'=([\\d.]+)'))[1]),0);
 const end=lines.at(-1);
 const status=end.startsWith('{"tag"')?JSON.parse(end).status:null;
 return {req,done,status,afterFirst:sum('decoded')/(sum('last')-sum('first')),attempts:sum('attempted'),accepted:sum('accepted')};
}
const ref=read('base1');
assert.equal(ref.status,0);
for (const name of process.argv.slice(2)){
 const {req,done,...data}=read(name);
 assert.deepEqual(req,ref.req.slice(0,req.length));
 assert.deepEqual(done,ref.done.slice(0,done.length));
 console.log({name,matched:done.length,...data});
}
const guards=process.argv.slice(2).length?[]:['guard1'];
for(const name of guards){
 const r=read(name);
 const old=read('../0095-q8-split/guard1');
 assert.equal(r.status,0);
 assert.deepEqual(r.req,old.req);assert.deepEqual(r.done,old.done);
 const checks=fs.readFileSync(__dirname+'/'+name+'.txt','utf8').match(/^dflash_check=.*$/gm);
 assert.equal(checks.length,4);
 const errors=checks.map(l=>Number(l.match(/scalars=16384 rel_l2=(.*)/)[1]));
 assert(Math.max(...errors)<1e-3);
 console.log({name,matched:r.done.length,errors,attempts:r.attempts,accepted:r.accepted});
}
