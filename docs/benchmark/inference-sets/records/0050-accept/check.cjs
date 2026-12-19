const fs=require("fs"),assert=require("node:assert/strict"),dir=__dirname+"/";
const sum=(arr,fn)=>arr.reduce((v,x)=>v+fn(x),0), pct=(arr,r)=>arr.sort((a,b)=>a-b)[Math.floor(arr.length*r)];
const cases=[], refs={}, issues=[];
for(const round of [1,2])for(const w of ["long",8,1,4,2])for(const mode of ["frozen","0045","default"]){
 const file="r"+round+"-"+w+"-"+mode+".txt";
 if(!fs.existsSync(dir+file)) continue;
 const s=fs.readFileSync(dir+file,"utf8"),n=w==="long"?1:32,width=w==="long"?1:w;
 const done=[...s.matchAll(/^done=(\d+) input=(\d+) output=(\d+) stop=(\S+) ttft=([\d.]+) total=([\d.]+) tokens=(\[.*\])/gm)];
 if(done.length!==n){console.log(file,"pending",done.length);continue}
 const req=[...s.matchAll(/^request=(\d+) limit=(\d+) ids=(\[.*\])/gm)];
 const waves=[...s.matchAll(/^wave=(\d+) lanes=(\d+) first=([\d.]+) last=([\d.]+) decoded=(\d+).*?misses=(\d+) wait_ms=([\d.]+).*?times=(.*)$/gm)];
 const peaks=[...s.matchAll(/^peak_bytes=(\d+) rss_bytes=(\d+) faults=(\d+) cpu_ms=(\d+)/gm)];
 assert.equal(waves.length,n/width);assert.equal(req.length,n);
 assert(s.startsWith("waves="+width+" weights=All wfmt=Q4 threads="+(width===8?16:width===4?12:8)+" cap=256 residual=false prefix=0 "));
 assert(s.split("\n")[0].includes("mtp=true kv=fp32 wide=true vnni=Q16 depth=auto joint=true"));
 const key=w==="long"?"long":"normal";
 const base=refs[key]??={};
 let diffs=[];
 for(let i=0;i<n;i++){
   const m=done[i];assert.equal(+m[1],i);assert.equal(+req[i][1],i);assert.equal(JSON.parse(req[i][3]).length,+m[2]);
   const ids=JSON.parse(m[7]); assert.equal(ids.length,+m[3]);
   const ref=base[i]??={ids,input:req[i][3],max:req[i][2]};
   assert.equal(req[i][3],ref.input);assert.equal(req[i][2],ref.max);
   if(ids.length!==ref.ids.length||ids.some((t,j)=>ref.ids[j]!==t))diffs.push(i);
 }
 if(diffs.length)issues.push({file,diffs});
 const speed=a=>sum(a,m=>+m[5])/sum(a,m=>m[4]-m[3]);
 const times=waves.flatMap(m=>[...m[8].matchAll(/\(([\d.]+),/g)].slice(1).map(t=>+t[1]));
 const row={round,w,mode,tokens:sum(done,m=>+m[3]),diffs,loadMs:+s.match(/load_ms=([\d.]+)/)[1],ttft:pct(done.map(m=>+m[5]),.5),decode:speed(waves),total:sum(waves,m=>+m[4]),first:speed(waves.slice(0,1)),rest:n>1?speed(waves.slice(1)):null,p95:pct(times,.95),misses:sum(waves,m=>+m[6]),waitMs:sum(waves,m=>+m[7]),peakGiB:Math.max(...peaks.map(m=>+m[1]))/2**30,cpuMs:+peaks.at(-1)[4],inputRange:[Math.min(...req.map(m=>JSON.parse(m[3]).length)),Math.max(...req.map(m=>JSON.parse(m[3]).length))]};
 cases.push(row);
 console.log(file,row.tokens, +row.decode.toFixed(2),+row.ttft.toFixed(3),+row.total.toFixed(2),diffs);
}
if(cases.length===30)fs.writeFileSync(dir+"results.json",JSON.stringify({cases,issues},null,2)+"\n");
