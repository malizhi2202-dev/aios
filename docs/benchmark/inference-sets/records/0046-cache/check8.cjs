const fs=require('fs')
let ref
for(const f of ['map','single','lru','map2','single2','map3']){
 if(!fs.existsSync(__dirname+'/'+f+'.log'))continue
 const s=fs.readFileSync(__dirname+'/'+f+'.log','utf8')
 const a=[...s.matchAll(/^wave=\d+ lanes=1 first=([\d.]+) last=([\d.]+) decoded=(\d+)/gm)]
 const b=[...s.matchAll(/^done=(\d+) .*?ttft=([\d.]+) total=([\d.]+) tokens=(\[.*\])/gm)]
 const sum=fn=>a.reduce((v,m)=>v+fn(m),0)
 const med=b.map(m=>+m[2]).sort((a,b)=>a-b)[16]
 ref??=b
 console.log(f,s.match(/prefix=\d+/)?.[0],a.length,b.length,'ttft',med,'decode',sum(m=>+m[3])/sum(m=>m[2]-m[1]),'total',b.reduce((v,m)=>v+Number(m[3]),0),'diff',b.filter((m,i)=>m[4]!==ref[i]?.[4]).map(m=>m[1]))
}


