// Recompute from archived raw logs. No model or GPU required.
const {execFileSync}=require('node:child_process');
const fs=require('node:fs'),assert=require('node:assert/strict');
const dir=__dirname+'/';
const sizes=process.argv.slice(2);
function table(columns,rows){
 console.log('| '+columns.join(' | ')+' |');
 console.log('|'+columns.map(()=>'---').join('|')+'|');
 for(const row of rows)console.log('| '+row.join(' | ')+' |');
 console.log();
}
const n=x=>x.toFixed(2),pct=x=>(x>0?'+':'')+n(x)+'%';
const models=[];
for(const size of sizes.length?sizes:['4','06']){
 const read=(script)=>{
   const obj=JSON.parse(execFileSync(process.execPath,[dir+script+'.cjs',size]));
   assert.deepEqual(obj,JSON.parse(fs.readFileSync(dir+size+'-'+script+'.json','utf8')));
   assert.deepEqual(obj.diffs,[]);
   return obj;
 };
 const report=read('report'),plain=read('plain');
 models.push({model:size==='4'?'4B':'0.6B',report,plain});
}
const lanes=[['s','decode','单路 16 生成'],['l','decode','单路 64 生成'],['s','full','单路 16 全程'],['l','full','单路 64 全程'],...[2,4,8].map(w=>['w'+w,'full',w+' 路合计'])];
console.log('# 0083 实测明细\n\n所有速度均为 token/s。生成排除首字，全程和批处理含预填充，均不含进程加载。正向依次运行 A1、B1，反向依次运行 B2、A2。A 为 CPU，B 为混合。增幅均以 CPU 为分母。合并时按总 token 除以总用时，未剔除尖峰。\n');
for(const {model,report:r,plain:p} of models){
 console.log('## '+model+' 监控轮次\n');
 table(['负载','A1','B1','B2','A2','正向增幅','反向增幅','CPU 合并','混合合并','合并增幅','每路 CPU → 混合'],lanes.map(([k,m,name])=>[
  name,...['a1','b1','b2','a2'].map(t=>n(r.means[t][k][m])),...['1','2'].map(t=>pct(r.changes[t][k][m])),
  n(r.means.a[k][m]),n(r.means.b[k][m]),pct(r.changes.combined[k][m]),k[0]==='w'?n(r.means.a[k].perLane)+' → '+n(r.means.b[k].perLane):'同左'
 ]));
 table(['输出','后端','总秒数','首字均值 ms','首字 P95','步长 P50 ms','步长 P95','步长最大值'],['s','l'].flatMap(k=>['a','b'].map(t=>{
  const a=r.means[t][k];
  return [k==='s'?16:64,t==='a'?'CPU':'混合',...[a.seconds,a.firstMs,a.firstP95,a.stepP50,a.stepP95,a.stepMax].map(n)];
 })));
 for(const [kind,list] of Object.entries(r.byId)){
   const minus=list.filter(a=>a.decodePct<0);
   console.log((kind==='short'?'16':'64')+' token 单路按题合计生成变慢 '+minus.length+'/'+list.length+(minus.length?'，题号 '+minus.map(x=>x.id).join('、'):'')+'。逐题变化见 ['+model+' 数据]('+r.size+'-report.json) 的 byId。\n');
 }
 table(['轮次','负载','墙钟 s','加载 s','进程峰值 MiB','CPU 占比','GPU 有效采样','整卡利用率均值','整卡峰值 MiB','投影次数','投影向量','投影 s'],Object.entries(r.resources).flatMap(([t,values])=>values.map((v,i)=>[
  t,i?'长':'短',n(v.wall),n(v.loadMs/1000),n(v.peakMiB),n(v.cpuPct32)+'%',v.valid+'/'+v.samples,t[0]==='a'?'—':n(v.gpuPct)+'%',t[0]==='a'?'—':v.cardMiB,v.calls,v.vectors,n(v.projected/1000)
 ])));
 console.log('## '+model+' 关闭外部监控的复测\n');
 table(['负载','A1','B1','B2','A2','正向增幅','反向增幅','CPU 合并','混合合并','合并增幅'],lanes.filter(([k])=>k!=='l').map(([k,m,name])=>{
  const id=k==='s'?m:k,g=p.grouped,a=g.combined[id];
  return [name,n(g[1][id].cpu),n(g[1][id].dx),n(g[2][id].dx),n(g[2][id].cpu),pct(g[1][id].pct),pct(g[2][id].pct),n(a.cpu),n(a.dx),pct(a.pct)];
 }));
 table(['轮次','加载 s','墙钟 s','首字均值 ms','步长 P50 ms','步长 P95','步长最大值'],Object.entries(p.trials).map(([t,v])=>[t,...[v.load,v.wall,v.firstMs,v.p50,v.p95,v.max].map(n)]));
 const totals={};
 for(const t of ['a1','b1','b2','a2']){
  const file=dir+r.size+'-plain-'+t+'.err.txt';
  const log=fs.readFileSync(file,'utf8').split(/\r?\n/);
  const add=(a,b)=>a+b;
  totals[t]=log.filter(x=>x.startsWith('first_ns=')).slice(1)
   .map(line=>JSON.parse(line.split('gaps_ns=')[1]).reduce(add,0));
  assert.equal(totals[t].length,32);
  assert.equal(totals[t].reduce(add,0),p.trials[t].times.decode);
 }
 const slower=totals.a1.flatMap((v,i)=>totals.b1[i]+totals.b2[i]>v+totals.a2[i]?[i]:[]);
 console.log('补测单路按题合计生成变慢 '+slower.length+'/32'+(slower.length?'，题号 '+slower.join('、'):'')+'。\n');
}
