const fs=require('node:fs'),assert=require('node:assert/strict');
let reference;
const sum=(xs,f)=>xs.reduce((v,x)=>v+f(x),0);
for(const mode of ['q4','control']){
 const file=__dirname+'/'+mode+'.txt';
 if(!fs.existsSync(file)) continue;
 const s=fs.readFileSync(file,'utf8');
 const samples=[...s.matchAll(/^resident_pid=(\d+) after_waves=(\d+) valid_pages=(\d+) pages=(\d+)/gm)];
 for(const m of samples) console.log(mode,m[1],m[2],m[3],m[4],(100*m[3]/m[4]).toFixed(4)+'%');
 assert.equal((s.match(/^waves=/gm)||[]).length,1);
 const waves=[...s.matchAll(/^wave=(\d+) lanes=1 first=([\d.]+) last=([\d.]+) decoded=(\d+)/gm)];
 const outputs=[...s.matchAll(/^done=(\d+) input=(\d+) output=(\d+) stop=(\S+) ttft=([\d.]+) total=([\d.]+) tokens=(\[.*\])/gm)];
 console.log(mode,'n',outputs.length);
 for(let i=0;i<3 && outputs.length>=32*(i+1);i++){
   const rows=outputs.slice(i*32,(i+1)*32), w=waves.slice(i*32,(i+1)*32);
   const tokens=rows.map((m,k)=>{assert.equal(+m[1],k);assert.equal(+w[k][1],32*i+k);return m[7]});
   reference??=tokens;
   const diff=tokens.flatMap((s,j)=>s===reference[j]?[]:[j]);
   const seconds=sum(w,m=>+m[3]);
   console.log(mode,i,'tokens',sum(rows,m=>+m[3]),'decode',sum(w,m=>+m[4])/sum(w,m=>m[3]-m[2]),'TTFT',w.map(m=>+m[2]).sort((x,y)=>x-y)[16],'total',seconds,'diff',diff)
   if(diff.length)process.exitCode=1;
 }
}
