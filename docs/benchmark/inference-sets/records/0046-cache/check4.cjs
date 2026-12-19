const fs=require("fs");
const data=fs.readFileSync(__dirname+"/4b.log","utf8");
const rows=[...data.matchAll(/^(\d+) (\d+) (\d+) ([\d.]+) (\d+) (\d+) (\[.*?\])/gm)]
const ref=rows.filter(m=>m[1]==0)
for(let i=0;i<4;i++){
 const r=rows.filter(m=>m[1]==i);
 const sec=r.reduce((s,m)=>s+Number(m[4]),0);
 const n=r.reduce((s,m)=>s+JSON.parse(m[7]).length,0)
 console.log(i,r.length,n,sec,n/sec,'diff',r.filter(m=>m[7]!==ref[m[2]]?.[7]).map(m=>m[2]))
}
