const fs=require('node:fs'),assert=require('node:assert/strict'),{execFileSync}=require('node:child_process');
const d=__dirname+'/', bank=d+'../../',args=process.argv.slice(2);
const read=f=>fs.readFileSync(f,'utf8').trimEnd().split(/\r?\n/);
const quick=args.includes('quick'),check=args.includes('--check');
const suffix=quick?'quick':'mixed';
const tags=(quick?['cold0']:['cold1','base1','base2','cold2']).map(t=>'q8-k42s96-'+suffix+'-'+t);
const clean=x=>x.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]/gu,'');
if(!quick){
 const seen=new Set();
 for(const file of fs.readdirSync(bank).filter(s=>/^\d{4}-.*\.tsv$/.test(s)&&+s.slice(0,4)<84)){
  for(const l of read(bank+file).slice(1))seen.add(clean(l.split('\t').at(-1)));
 }
 for(const sub of fs.readdirSync(bank+'records').filter(s=>/^\d{4}-/.test(s)&&+s.slice(0,4)<84)){
  const f=bank+'records/'+sub+'/mixed.tsv';
  if(fs.existsSync(f))for(const l of read(f).slice(1))seen.add(clean(l.split('\t').at(-1)));
 }
 const [head,...rows]=read(bank+'0084-overlap84.tsv');
 assert.equal(rows.length,32);
 let long=0;
 const input=rows.map((l,i)=>{
   const a=l.split('\t');assert.equal(a.length,7);assert.equal(+a[1],i);
   if(a[4]==='long'){a[3]='256';long++}else a[3]='16';
   assert.ok(!seen.has(clean(a[6])),a[6]);seen.add(clean(a[6]));
   return a.join('\t');
 });
 assert.equal(long,8);
 if(check||fs.existsSync(d+'mixed.tsv'))assert.deepEqual(read(d+'mixed.tsv'),[head,...input]);
 else fs.writeFileSync(d+'mixed.tsv',[head,...input].join('\n')+'\n',{flag:'wx'});
 if(args.includes('--prepare'))process.exit(0);
}
const run=(file,params)=>execFileSync(process.execPath,[d+file+'.cjs',...params],{encoding:'utf8',maxBuffer:8<<20});
const trace=p=>read(p).filter(l=>/^(request|done)=/.test(l)).map(l=>l.replace(/ ttft=\S+ total=\S+ /,' '));
const ref=quick?d+'../../../records/20261221-general-lab/final/35.txt':d+tags[0]+'.txt';
const stable=t=>read(d+t+'.txt').filter(l=>l.startsWith('wave=')).map(l=>[...l.matchAll(/\([\d.]+, (\d+), (\d+), (\d+)\)/g)].map(m=>m.slice(1)));
const start=+(args.find(a=>a.startsWith('--start='))?.split('=')[1]||0);
for(const [i,tag] of tags.entries()){
 const f=d+tag+'.txt';
 if(!check&&i>=start)console.log(run('run',[tag]));
 const report=JSON.parse(run('check',tags.slice(0,i+1)));
 const out=d+suffix+(i+1)+'.json';
 if(check||i<start)assert.deepEqual(report,JSON.parse(fs.readFileSync(out,'utf8')));
 else fs.writeFileSync(out,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
 assert.deepEqual(trace(f),trace(ref));
 const base=report[0],r=report.at(-1);
 for(const k of ['misses','attempted','accepted','gpuVectors','routed','gen'])assert.equal(r[k],base[k]);
 assert.deepEqual(stable(tag),stable(tags[0]));
 console.log(tag,r.decode,r.gen,r.misses);
}
