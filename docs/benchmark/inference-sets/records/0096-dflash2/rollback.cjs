// Compare to the same-width MTP logs recorded before removing DFlash2.
const fs=require('node:fs'),assert=require('node:assert/strict');
const exe='output/aios-lab/release/aios-lab.exe';
const bytes=fs.readFileSync(exe);
for(const flag of ['AIOS_LAB_DFLASH2','AIOS_LAB_DFLASH_CHECK','dflash_wave='])assert(!bytes.includes(flag));
assert(bytes.includes('AIOS_CPU_MTP_MARGIN'));
function parse(tag) {
 const lines=fs.readFileSync(__dirname+'/'+tag+'.txt','utf8').trim().split(/\r?\n/);
 const get=k=>lines.filter(l=>l.startsWith(k+'='));
 const header=JSON.parse(lines[0]);
 assert.equal(JSON.parse(lines.at(-1)).status,0);
 assert.match(get('waves')[0],/wfmt=Q8 .*mtp=true .*joint=true/);
 assert.equal(get('dflash2').length,0);
 const waves=get('wave'),number=(s,key)=>Number(s.match(new RegExp('\\b'+key+'=([\\d.]+)'))[1]);
 const sum=k=>waves.reduce((n,l)=>n+number(l,k),0);
 const done=get('done').map(s=>s.replace(/ ttft=.* tokens=/,' '));
 const counts=waves.map(l=>['scored','attempted','accepted','decoded','depth'].map(k=>number(l,k)));
 return {header,done,requests:get('request'),counts,tps:sum('decoded')/(sum('last')-sum('first')),attempted:sum('attempted'),accepted:sum('accepted')};
}
const report=[];
for(const [mode,width] of Object.entries({base:1,two:2,quad:4,wide:8})){
 const old=parse(mode+'2'),fresh=parse(mode+'4');
 assert.deepEqual(fresh.header.opts,old.header.opts);
 assert.deepEqual(fresh.header.args,old.header.args);
 for(const [path,hash] of Object.entries(old.header.hashes))
  if(!path.startsWith('output/aios-lab/'))assert.equal(fresh.header.hashes[path],hash);
 assert.equal(fresh.header.hashes[exe],require('node:crypto').createHash('sha256').update(bytes).digest('hex'));
 assert.equal(fresh.done.length,width===1?34:32);
 for(const key of ['requests','done','counts'])assert.deepEqual(fresh[key],old[key],mode+' '+key);
 report.push({width,matched:fresh.done.length,attempted:fresh.attempted,accepted:fresh.accepted,tps:fresh.tps});
}
console.log(JSON.stringify(report,null,2));
