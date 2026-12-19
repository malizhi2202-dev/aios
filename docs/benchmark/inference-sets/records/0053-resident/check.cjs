const fs=require('fs'),assert=require('node:assert/strict'),dir=__dirname+'/';
const data=[],sum=(a,f)=>a.reduce((v,x)=>v+f(x),0);
let gold;
for (const width of [2,4,8,1]){
 const path=dir+'w'+width+'.txt';if(!fs.existsSync(path))continue;
 const s=fs.readFileSync(path,'utf8'),n=32/width;
 const pid=s.match(/preload=q4 pid=(\d+)/)?.[1];
 const samples=[...s.matchAll(/^resident_pid=(\d+) after_waves=(\d+) valid_pages=(\d+) pages=(\d+)/gm)];
 const out=[...s.matchAll(/^done=(\d+) input=(\d+) output=(\d+) stop=(\S+) ttft=([\d.]+) total=([\d.]+) tokens=(\[.*\])/gm)];
 const w=[...s.matchAll(/^wave=(\d+) lanes=(\d+) first=([\d.]+) last=([\d.]+) decoded=(\d+).*?misses=(\d+) wait_ms=([\d.]+).*?times=(.*)$/gm)];
 console.log(width,pid,out.length,samples.map(m=>(100*m[3]/m[4]).toFixed(2)));
 if(out.length<32)continue;
 assert(s.startsWith('waves='+width+' weights=All wfmt=Q4 threads='+(width===8?16:width===4?12:8)+' cap=256 residual=false prefix=0 '));
 assert.equal(s.match(/^waves=/gm).length,1);
 const req=[...s.matchAll(/^request=(\d+) limit=(\d+) ids=(\[.*\])/gm)];
 const rows=[];
 for(let i=0;i<3 && out.length>=32*(i+1);i++){
  const waves=w.slice(n*i,n*(i+1)),o=out.slice(32*i,32*(i+1));
  const sample=samples[i+1];
  assert.equal(sample[1],pid);assert.equal(+sample[2],(i+1)*n);
  assert.equal(waves.length,n);waves.forEach((m,j)=>{assert.equal(+m[1],n*i+j);assert.equal(+m[2],width)});
  const tokens=o.map((m,j)=>{const r=req[i*32+j];assert.equal(+r[1],j);assert.equal(+r[2],16);assert.equal(+m[1],j);assert.equal(JSON.parse(m[7]).length,+m[3]);return r[3]+'|'+m[7]});
  gold??=tokens;const diff=tokens.flatMap((s,j)=>s===gold[j]?[]:[j]);
  const seconds=sum(waves,m=>+m[4]),decodeSec=sum(waves,m=>m[4]-m[3]),decoded=sum(waves,m=>+m[5]);
  const times=waves.flatMap(m=>[...m[8].matchAll(/\(([\d.]+),/g)].slice(1).map(t=>+t[1])).sort((a,b)=>a-b);
  const ttft=o.map(m=>+m[5]).sort((a,b)=>a-b)[16];
  const totalTokens=sum(o,m=>+m[3]);
  assert.equal(totalTokens-32,decoded);
  rows.push({i,diff,totalTokens,seconds,decodeSec,decoded,decode:decoded/decodeSec,ttft,p95:times[Math.floor(times.length*.95)],misses:sum(waves,m=>+m[6]),resident:+sample[3]/sample[4]});
  console.log(i,(decoded/decodeSec).toFixed(2),ttft.toFixed(3),seconds.toFixed(2),totalTokens,diff);
 }
 if(rows.length===3){
  const measured=rows.slice(1);
  const item={width,pid,rows,decode:sum(measured,r=>r.decoded)/sum(measured,r=>r.decodeSec),endToEnd:sum(measured,r=>r.totalTokens)/sum(measured,r=>r.seconds),ttft:sum(measured,r=>r.ttft)/2,seconds:sum(measured,r=>r.seconds)/2};
  console.log('combined',width,item.decode,item.endToEnd,item.ttft,item.seconds);data.push(item)
 }
}
if(data.length===4)fs.writeFileSync(dir+'summary.json',JSON.stringify(data,null,2)+'\n');
