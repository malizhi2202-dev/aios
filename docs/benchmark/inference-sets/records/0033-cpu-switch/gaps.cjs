const fs=require('node:fs');
const quantile=(v,p)=>v.slice().sort((a,b)=>a-b)[Math.ceil(p*v.length)-1];
for (const name of process.argv.slice(2)) {
  const lines=fs.readFileSync(__dirname+'/'+name+'.txt','utf8').trim().split(/\r?\n/);
  let input,output=0;
  const calls=[];
  for(const line of lines) {
    if (line.startsWith('request=')) input=JSON.parse(line.split(' ids=')[1]).length;
    if (!line.startsWith('pos=')) continue;
    const s=Object.fromEntries(Array.from(line.matchAll(/(\w+)=([^ ]+)/g),([,k,v])=>[k,+v]));
    if (s.pos<input) continue;
    output++;
    if (!s.bonus) calls.push(s);
  }
  const sum=k=>calls.reduce((n,s)=>n+(s[k]??0),0);
  const gaps=calls.map(s=>s.ms);
  const all=gaps.concat(Array(output-calls.length).fill(0));
  console.log(JSON.stringify({name,output,calls:calls.length, p95:quantile(all,.95), release_p95:quantile(gaps,.95),
    p99:quantile(all,.99),max:Math.max(...gaps),over240:gaps.filter(ms=>ms>240).length,
    over300:gaps.filter(ms=>ms>300).length,excess_ms:gaps.reduce((n,x)=>n+Math.max(0,x-240),0),
    depth_stop:sum('depth_stop'),late_stop:sum('late_stop'),shared:sum('shared'),later:sum('shared_later'),
    wait_per_token:sum('wait_ms')/output, by_depth:[0,1,2,3,4].map(d=>{
      const rows=calls.filter(s=>s.attempted===d);
      return {d,n:rows.length,accepted:rows.reduce((n,s)=>n+s.accepted,0),median:quantile(rows.map(s=>s.ms),.5)};
    })}));
}
