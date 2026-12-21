const {result,runs}=require('./summary.json');
const f=(v,p=2)=>v.toFixed(p),pct=x=>(x>0?'+':'')+f(x)+'%';
const list=['B1','A1','A2','B2','hotFirst','coldFirst'];
const names=['B1','A1','A2','B2','A 合计','B 合计'];
function table(head,rows){
 console.log('| '+head.join(' | ')+' |');
 console.log('|'+head.map(()=>'---').join('|')+'|');
 for(const row of rows)console.log('| '+row.join(' | ')+' |');
 console.log('');
}
console.log('# 0084 分项统计\n\n每个时间值取本组总时间除以本组首字后实际生成 token 数。首字时间按题统计，加载时间按进程统计。A 为先提交 GPU，B 为先发冷读。速度单位均为 token/s。先跑反向 B1、A1，再跑正向 A2、B2。\n');
for (const k of ['all','16','256']){
 const r=result[k];
 console.log('## '+(k==='all'?'全部 32 题':k+' token 上限')+'\n');
 table(['轮次','题数','生成数','生成秒数','生成速度','含首字速度','平均首字 ms','首字 P95 ms'],list.map((t,i)=>{
   const v=r[t];return [names[i],v.count,v.gen,...[v.seconds,v.decode,v.full,v.firstMs,v.firstP95].map(n=>f(n))];
 }));
 table(['轮次','发读批数','延后提交 GPU','完全覆盖批数','覆盖时长占比','发读至完成 ms','未覆盖 ms','收取耗时 ms','GPU 等待 ms','合计等待 ms'],list.map((t,i)=>{
   const v=r[t];return [names[i],v.groups,v.delayed,v.hidden,f(v.maskedPct)+'%',...[v.span,v.tail,v.wait,v.gpu,v.waitAndGpu].map(n=>f(n,3))];
 }));
 table(['轮次','生成 ms','MoE ms','共享计算 ms','命中计算 ms','未命中计算 ms','MoE 其他 ms','词表 ms','草稿 ms'],list.map((t,i)=>{
   const v=r[t];return [names[i],...[v.tokenMs,v.moe,v.dense,v.hits,v.cold,v.other,v.head,v.draft].map(n=>f(n,3))];
 }));
 console.log('B 相对 A 的生成速度，正向 '+pct(r.delta.forward)+'，反向 '+pct(r.delta.reverse)+'，合并 '+pct(r.delta.decode)+'。合计变慢 '+r.slower.length+'/'+r.A1.count+' 题'+(r.slower.length?'，题号 '+r.slower.join('、'):'')+'。\n');
}
console.log('## 资源和设备\n\n墙钟包含进程启动。CPU 秒数为线程累计时间，显卡利用率与峰值显存为整卡抽样。间隔统计以生成批步为单位。\n');
table(['日志','墙钟 s','加载 ms','间隔 P95 ms','CPU s','峰值 GiB','GPU 均值','有效样本','整卡峰值 MiB'],runs.map((r,i)=>[
 '['+names[i]+']('+r.tag+'.txt)',f(r.seconds),f(r.loadMs),f(r.intervalP95),f(r.cpuSeconds),f(r.peakGiB),r.gpuMeanPct==null?'—':f(r.gpuMeanPct)+'%','['+r.valid+'/'+r.samples+']('+r.tag+'.csv)',r.cardPeakMiB
]));
console.log('## 每题生成时间\n\n按两轮合计，耗时单位为秒。末列为两组都去掉该题时的整体速度变化，正式成绩始终保留全部题。\n');
table(['题号','A 秒','B 秒','B 速度变化','去掉该题'],result.all.byId.map(p=>[p.id,f(p.base,4),f(p.cold,4),pct(p.pct),pct(p.excluding)]));
