const fs=require('fs');
const root=process.argv[2]||'output/cpu-tiles';
const s=JSON.parse(fs.readFileSync(root+'/fresh-summary.json'));
const {arms}=require('./plan.cjs');
const cell=(arm,c)=>s.cells.find(x=>x.arm===arm&&x.c===c);
const delta=(x,y)=>100*(x/y-1),f=x=>x.toFixed(2);
const output=[];
for(const c of [1,4,8,48,64]){
 const rows=arms.map(a=>cell(a,a==='main'?Math.min(8,c):c));
 const [m,a,o,att,ffn,b,learn,share,joint]=rows;
 for(const [index,x] of rows.entries()){
    if(index===0&&c>8)continue;
    const row={c,arm:x.arm,all:x.tps,full:x.loaded.tps,first95:x.latency.ttft95/1000,end95:x.latency.p95/1000};
    for(const base of [m,a,o,b,learn]){
       for(const k of ['all','full']){
          if(k==='full'&&base.c!==c)continue;
          const r=k==='all'?x:x.loaded,y=k==='all'?base:base.loaded;
          const diff=r.rounds.map((v,i)=>delta(v,y.rounds[i]));
          row[k+'_'+base.arm]=[delta(r.tps,y.tps),diff.filter(t=>t>0).length,Math.min(...diff),Math.max(...diff)];
       }
    }
    row.retained=100*(x.tps-m.tps)/(a.tps-m.tps);
    if(x.tuning[0]){
       const sums=x.tuning.reduce((v,t)=>v.map((x,i)=>x+t.counts[i]),Array(9).fill(0));
       row.actions=sums;
       row.learned=[0,1,2].map(i=>x.tuning.reduce((n,t)=>n+t.last[i],0));
       row.used=[0,1,2].map(i=>x.tuning.reduce((n,t)=>n+t.used[i],0));
    }
    output.push(row);
 }
}
module.exports={output,cell,delta,f,s};
if(require.main===module){
 const vers=process.argv.slice(3);
 console.log('arm slots total full TTFT95 P95 vsMain vsA/wins vsA_full/wins vsOff vsB vsC kept%');
 for(const r of output){
    if(vers.length&&!vers.includes(r.arm))continue;
    const p=k=>f(r[k][0])+'/'+r[k][1];
    console.log(r.arm,r.c,...[r.all,r.full,r.first95,r.end95,r.all_main[0]].map(f),p('all_route'),p('full_route'),p('all_off'),p('all_shape'),p('all_learn'),f(r.retained));
 }
 console.log('prior',s.previous,'range',Math.min(...s.inputs.map(x=>x[1])),Math.max(...s.inputs.map(x=>x[1])),'EOS',s.inputs.filter(x=>x[3]).length,'power',Array.from(new Set(s.resources.flatMap(x=>x.ac))));
 console.log('working GiB',arms.map(a=>a+' '+f(Math.max(...s.resources.filter(r=>r.arm===a).map(x=>x.peak))/2**30)).join(' '));
}
