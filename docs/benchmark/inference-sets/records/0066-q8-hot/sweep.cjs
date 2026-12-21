// Profiles are system-wide samples from each process launch until exit.
const fs=require('node:fs'),dir=__dirname+'/';
const read=p=>fs.readFileSync(dir+p,'utf8').trim();
const round=x=>Number(x.toFixed(3));
function sample(tag){
  const p=tag+'.csv';
  if(!fs.existsSync(dir+p))return null;
  const lines=read(p).split(/\r?\n/);
  const rows=lines.map(l=>l.split(',').slice(1).map(Number)).filter(r=>r.length===4&&r.every(Number.isFinite));
  if(!rows.length)return {raw:lines.length,samples:0};
  const peak=i=>Math.max(...rows.map(r=>r[i]));
  return {samples:rows.length,raw:lines.length,avgUtil:round(rows.reduce((s,r)=>s+r[0],0)/rows.length),
    peakUtil:peak(0),peakMiB:peak(1),peakWatts:peak(2),peakTemp:peak(3)};
}
const groups={threads:['bs96-long-r2a','k42s96-long-r2a','k42s96-long-r2b',...[12,16,10,6].map(t=>'k42s96-long-r2t'+t+'a')]};
for(const load of ['two','four','eight'])groups[load]=['bs96','k42s96'].map(mode=>mode+'-'+load+'-r2a');
for(const n of [6,10,12,16])groups['match'+n]=['bs96','k42s96'].map(mode=>mode+'-long-r2t'+n+'a');
for(const name of process.argv.slice(2)){
  const tags=groups[name].map(id=>'q8-'+id);
  const check=require('node:child_process').spawnSync(process.execPath,[dir+'check.cjs',...tags],{encoding:'utf8'});
  if(check.status!==0){process.exitCode=1;console.error(check.stderr||name+' contains token differences')}
  const runs=JSON.parse(check.stdout);
  for(const run of runs){
    run.board=sample(run.tag);
    run.cpuProcessCores=round(run.cpu/run.wall);
    console.log(run.tag,run.decode,run.full,run.wall,run.wait,run.peak,run.cpuProcessCores,run.board?.avgUtil,run.board?.peakMiB);
  }
  fs.writeFileSync(dir+name+'.json',JSON.stringify(runs,null,2)+'\n');
}
