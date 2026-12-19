const fs=require('fs'), {cases}=require('./results.json');
const sum=(a,f)=>a.reduce((s,x)=>s+f(x),0)
const lines=['## 两轮验收结果','','每档先后两轮合并，解码速率按总解码 token 除以总解码时间，首字为两次 P50 均值，总耗时按两轮平均，不含进程加载。首批和余批各列是两轮速率均值。峰值为日志最大 peak_bytes。详细单轮数据见 results.json。','','|路数|模式|解码 t/s|相对原程序|首字秒|总耗时秒|首批 t/s|余批 t/s|P95 间隔 ms¹|峰值 GiB|差异题数|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'];
for(const w of [1,2,4,8,'long']){
 let base;
 for(const mode of ['frozen','0045','default']){
 const a=cases.filter(x=>x.w===w&&x.mode===mode);
 const n=w==='long'?1:32;
 const speed=sum(a,x=>x.tokens-n)/sum(a,x=>(x.tokens-n)/x.decode);
 base??=speed;
 const avg=(key,d=2)=>(sum(a,x=>x[key])/2).toFixed(d);
 const r=[w,mode,speed.toFixed(2),((speed/base-1)*100).toFixed(1)+'%',avg('ttft',3),avg('total'),avg('first'),n===1?'—':avg('rest'),avg('p95',1),Math.max(...a.map(x=>x.peakGiB)).toFixed(2),sum(a,x=>x.diffs.length)];
 lines.push('|'+r.join('|')+'|')
 }
}
lines.push('','¹ 每轮 P95 取均值。long 为单路 256 token，其他档每轮 32 题。frozen 为 0045 历史原程序，0045 为新版逐位置路径，default 为未设置开关的新版。差异相对第一轮原程序 8 路或长回答，包含跨并发核对。');
fs.writeFileSync(__dirname+'/summary.md',lines.join('\n')+'\n')
console.log(lines.slice(5).join('\n'));

