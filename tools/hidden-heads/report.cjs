const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve('output',process.argv[2]||'hidden-heads');
const read=f=>fs.readFileSync(root+'/'+f,'utf8').trim();
const {runs,M,mismatch}=JSON.parse(read('results.json'));
const check=JSON.parse(read('diagnostics.json'));
assert.equal(mismatch.length,0);assert.equal(runs.length,14);
const queries=fs.readFileSync(read('set.txt'),'utf8').trim().split(/\r?\n/).slice(1).map(r=>r.split('\t'));
const names={base:'现有引擎',freq:'当前词频',ngram:'连续匹配',linear:'两个线性头',one:'近邻 1 步',near:'近邻 2 步',span:'近邻最多 7 步'};
const keys=Object.keys(names);
const f=(n,k=2)=>n.toLocaleString('en-US',{minimumFractionDigits:k,maximumFractionDigits:k});
const esc=v=>v.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const pc=n=>(n>0?'+':'')+f(n)+'%';
const h=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AIOS · 隐藏状态复用</title>',
'<style>body{margin:auto;padding:36px 5vw 72px;max-width:1100px;background:#f7f8fa;color:#1a3345;font:16px/1.7 system-ui,"Microsoft YaHei";font-variant-numeric:tabular-nums}small,aside{color:#4d6172}h1,h2{line-height:1.3}h1{font-size:clamp(26px,4vw,41px)}h2{font-size:23px;margin:36px 0 14px}h3{font-size:17px;margin:24px 0 10px}section{overflow:auto}table{min-width:100%;border-collapse:collapse;background:white;font-size:14px;text-align:right}td,th{padding:8px 12px;white-space:nowrap;border-bottom:1px solid #d9e1e5}th{background:#183246;color:white}td:first-child,th:first-child{text-align:left}aside{font-size:14px;margin:10px 0}i{display:inline-block;height:12px;margin-right:10px}b{color:#007160}tr:hover,details[open]{background:#e9f3f1}details{border-bottom:1px solid #d1dce1;padding:9px}summary{cursor:pointer}article{white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0;padding:12px;background:white}a{color:#03685c}</style>',
'<small>AIOS　/　Qwen3-4B-Instruct-2507　·　Q4_K_M　·　RTX 5070 Laptop</small><h1>复用隐藏状态，能少跑几次完整前向？</h1>',
'<p>32 道新题，七种配置，正反序各一次。每轮分别跑混合请求和全部单路请求，额外重复请求单列。所有配置的输出 ID 及停止原因逐题相同。</p>'];
h.push('<p>题集 '+esc(path.basename(read('set.txt')).slice(0,4))+'　·　每轮 '+M.solo.base.tokens+' 个输出 token　·　单路近邻最多 7 步 <b>'+pc(M.solo.span.gain)+'</b>　·　混合 <b>'+pc(M.mixed.span.gain)+'</b></p>');
h.push('<aside>回答中有 '+check.matched+' / '+check.count+' 个连续 4 token 的窗口也出现在训练回答中，占 '+f(check.matched*100/check.count)+'%。该比例只在事后统计。</aside>');
function table(head,rows){
 h.push('<section><table><thead><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>');
 for(const row of rows)h.push('<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>');
 h.push('</tbody></table></section>');
}
for(const kind of ['solo','mixed']){
 const D=M[kind],peak=Math.max(...keys.map(k=>D[k].tps));
 h.push('<h2>'+(kind==='solo'?'01　单路连续回答 32 题':'02　1、2、4、8 路混合')+'</h2>');
 table(['配置','平均 token/s','相对现有','完整前向','输出 / 完整前向','回读次数','预测耗时 ms','逻辑 MiB / token'],keys.map(k=>{
  const v=D[k];return [names[k],'<i style="width:'+f(112*v.tps/peak)+'px;background:'+(k==='base'?'#007564':v.tps===peak?'#b96528':'#7393ad')+'"></i>'+f(v.tps),k==='base'?'—':pc(v.gain),v.steps,f(v.perFull,3),v.reads,f(v.headMs),f(v.bytesToken)]
 }));
 h.push('<aside>完整前向含提示处理。逻辑投影字节按每次用到的矩阵计一次，包含输出头，不含 CPU 上的检索或预测权重。未测物理显存带宽。预测耗时包含从 GPU 回读状态。</aside>');
 table(['配置','首轮 / 反序 token/s','首字中位 ms','首字 P95 ms','间隔 P95 ms','连续命中两步 / 提供两步','全部接受 / 提议'],keys.map(k=>{
  const v=D[k];return [names[k],runs.filter(r=>r.mode===k).map(r=>f(r[kind].metrics.tps)).join(' / '),f(v.first),f(v.p95First),f(v.p95Gap),v.twos?v.pairHit+' / '+v.twos:'—',v.proposed?v.accepted+' / '+v.proposed:'—']
 }));
 const A=D.base;
 table(['配置','有候选 / 可预测','原首猜命中','新首猜命中','纠正 / 破坏','回读 ms','逻辑读取变化'],keys.map(k=>{
   const v=D[k];return [names[k],v.hints+' / '+v.opps,v.oldHit,v.newHit,v.helped+' / '+v.hurt,f(v.copyMs),pc(v.byteChange)]
 }));
 h.push('<aside>原首猜和新首猜同位置对比，只统计给出候选的机会。连续命中需要前两步都通过完整模型验证。每组后续路径会变化，首猜净增与最终减少的前向数可能不同。</aside>');
 if(kind==='mixed')table(['配置','单路','2 路','4 路','8 路'],keys.map(k=>[names[k],...[1,2,4,8].map(n=>f(D[k]['tps'+n]))]));
 h.push('<details><summary>题目构成对结论的影响</summary>');
 table(['对照','节省前向','前向减少 / 增加的批数','耗时比折算增幅','重采样中间 95%'],Object.entries(check[kind]).map(([key,q])=>{
   const [a,b]=key.split('_');
   return [names[a]+' 对 '+names[b],q.saved,q.fewer+' / '+q.more,pc(q.gain),q.interval.map(pc).join(' 至 ')]
 }));
 h.push('<aside>取两次耗时均值，按单题或并发批次成对重采样一万次。与上方先算每轮吞吐再平均的口径略有差别。区间只反映这批题的组成变化。</aside></details>');
 h.push('<details><summary>按输入和缓存命中分组查看首字 / 完成时间（毫秒）</summary>');
 table(['分组','题数',...keys.map(k=>names[k])],[['short','短问'],['long','长问'],['medium','中等长度'],['brief','简答'],['miss','无私有前缀命中'],['hit','私有前缀命中'],['repeat','额外重复']].map(([k,label])=>[label,A[k+'Count'],...keys.map(m=>A[k+'Count']?f(D[m][k+'First'],1)+' / '+f(D[m][k+'End'],1):'—')]));
 h.push('</details>');
}
h.push('<h2>03　资源采样</h2>');
table(['轮次','配置','GPU 峰值 MiB','SM MHz','最高温度 °C','进程私有 MiB','CPU 秒','原始记录'],runs.map((r,i)=>{
 const v=r.resources;return [i,names[r.mode],v.gpuMiB,v.smMHz??'—',v.maxTemp??'—',f(v.privatePeak/2**20),f(v.cpu),'<a href="'+r.file+'">输出</a>　<a href="'+r.file.replace('.txt','.csv')+'">设备</a>']
}));
h.push('<aside>GPU 为整卡采样，包含初始化。SM 时钟中位数和最高温度取显存大于 2,000 MiB、功率大于 40 W 的样本。峰值可能漏采。</aside><h2>04　逐题结果</h2><aside>展开可看原文和各方案单路耗时。部分输出到达生成上限。题号从零起。</aside>');
const rows=read(runs[0].file).split(/\r?\n/).filter(l=>l.startsWith('ROW\t1\t')).map(l=>l.split('\t'));
for(let i=0;i<32;i++){
 let text=rows[i][14];try{text=JSON.parse(text)}catch{}
 h.push('<details><summary>'+i+'　'+esc(queries[i][6])+'</summary><article>'+esc(text)+'</article>');
 table(['配置','输出 token','完整前向','首猜净增','平均预测 ms','平均总耗时 ms'],keys.map(k=>{
  const pair=runs.filter(r=>r.mode===k).map(r=>r.solo.groups[i]),v=pair[0];
  return [names[k],v.tokens,v.steps,v.helped-v.hurt,f((v.headNs+pair[1].headNs)/2e6),f((v.elapsed+pair[1].elapsed)/2000)]
 }));
 h.push('</details>')
}
h.push('</html>');
const html=h.join('\n');assert(!/NaN|undefined|Infinity/.test(html));assert.equal(html.match(/<article>/g).length,32);
fs.writeFileSync(root+'/report.html',html);
