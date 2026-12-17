const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve('output',process.argv[2]||'hidden-backends-v1');
const read=f=>fs.readFileSync(root+'/'+f,'utf8').trim();
const set=fs.readFileSync(read('set.txt'),'utf8').trim().split(/\r?\n/).slice(1).map(r=>r.split('\t'));
const names={cpu:'CPU · VNNI',packed:'GPU · Packed',tensor:'GPU · Tensor'};
const kinds={solo:'单路',mixed:'混合'};
const load=k=>JSON.parse(read(k));
const f=(n,d=2)=>n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const pct=n=>(n>0?'+':'')+f(n)+'%';
const gain=n=>'<b class="'+(n>=0?'up':'down')+'">'+pct(n)+'</b>';
const pair=(a,b)=>a+' → '+b;
const esc=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
'<title>AIOS · 跨后端隐藏状态复用</title>',
'<style>body{margin:auto;padding:36px 5vw 72px;max-width:1140px;background:#f7f8fa;color:#1a3345;font:16px/1.65 system-ui,"Microsoft YaHei";font-variant-numeric:tabular-nums}small,aside{color:#4d6172}h1,h2{line-height:1.3}h1{font-size:clamp(26px,4vw,41px)}h2{font-size:23px;margin:36px 0 14px}h3{font-size:17px;margin:24px 0 10px}section{overflow:auto}table{min-width:100%;border-collapse:collapse;background:white;font-size:14px;text-align:right}td,th{padding:8px 12px;white-space:nowrap;border-bottom:1px solid #d9e1e5}th{background:#183246;color:white}td:first-child,th:first-child{text-align:left}aside{font-size:14px;margin:10px 0}.up{color:#007160}.down{color:#993e14}tr:hover,details[open]{background:#e9f3f1}details{border-bottom:1px solid #d1dce1;padding:9px}summary{cursor:pointer}article{white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0;padding:12px;background:white}a{color:#03685c}</style>',
'<small>AIOS　/　Qwen3-4B-Instruct-2507　·　Q4_K_M　·　'+esc(path.basename(read('set.txt')))+'</small>',
'<h1>同一个预测库，三种执行路径</h1>',
'<p>在同一后端内比较原版与动态预测。每种配置跑两轮，每轮 32 题，混合后再逐题单路。预热、装载、额外重复单列。共 792 条记录核对了完整输出 ID、停止原因和输入信息。</p>'];
function table(head,rows){
 html.push('<section><table><thead><tr>'+head.map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>');
 for(const r of rows)html.push('<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>');
 html.push('</tbody></table></section>');
}
const all=[],raw={},env=[];
for(const [m,name] of Object.entries(names)){
 const {runs,M,mismatch,crossSchedule}=load(m+'/results.json'),D=load(m+'/diagnostics.json');
 assert.equal(runs.length,4);assert.equal(mismatch.length,0);
 for(const [k,label] of Object.entries(kinds)){
  const b=M[k].base,v=M[k].adaptive,d=D[k];
  all.push({id:m,k,name:name+' · '+label,b,v,d,runs});
 }
 raw[m]=read(m+'/00-base.txt').split(/\r?\n/).filter(l=>l.startsWith('ROW\t1\t')).map(l=>l.split('\t'));
 for(const r of runs){
  const q=r.resources;
  const link=m+'/'+r.file;
  env.push([name,'<a href="'+link+'">'+r.file+'</a>',f(q.wall),f(q.cpu),f(q.privatePeak/1048576),f(q.peak/1048576),'<a href="'+link.replace('.txt','.csv')+'">'+q.gpuMiB+'</a>',q.smMHz??'—',q.maxTemp??'—']);
 }
}
table(['执行路径','输出 token','原版 token/s','动态 token/s','平均变化','正序','反序','完整前向','计算位置'],all.map(({name,b,v})=>
 [name,b.tokens,f(b.tps),f(v.tps),gain(v.gain),pct(v.forwardGain),pct(v.reverseGain),pair(b.steps,v.steps),pair(b.positions,v.positions)]));
html.push('<aside>每次正式输出总数除以正式批次总耗时，然后对两轮吞吐取算术平均。正序是第 2 次对第 1 次，反序是第 3 次对第 4 次。完整前向包含提示输入，计算位置包含候选。原版和动态只在同一后端内核对输出。</aside>');
table(['执行路径','第 1–4 次 token/s','每步平均 ms','首字中位 ms','首字 P95 ms','间隔 P95 ms'],all.map(({name,b,v,runs,k})=>
 [name,runs.map(r=>f(r[k].metrics.tps)).join(' / '),pair(f(b.usPerStep/1000),f(v.usPerStep/1000)),...['first','p95First','p95Gap'].map(key=>pair(f(b[key]),f(v[key])))]));
html.push('<h2>01　补充复测</h2>');
const paired=load('cpu/paired.json');
html.push('<h3>CPU 同进程逐批交替</h3><aside>两个服务各保留自己的 KV。单路每四题交换先后顺序，混合每批交换。关闭额外的设备采样。逐条核对首次实测的 ID、前向、位置和预测决策。</aside>');
table(['CPU','原版 token/s','动态 token/s','变化','原版先跑','动态先跑','变快批数'],Object.entries(kinds).map(([k,name])=>{
 const {all,ab,ba}=paired[k];
 return [name,f(all.base),f(all.adaptive),gain(all.gain),pct(ab.gain),pct(ba.gain),all.faster+' / '+all.count];
}));
html.push('<h3>Packed 缩短候选链</h3><aside>观察到较长的单路间隔后在同一套题上复测。上下两档均与各自同轮基线对比。两档共用同一可执行文件。</aside>');
const short=load('packed3/results.json'),full=load('packed/results.json');
assert.equal(short.mismatch.length,0);
table(['配置','原版 → 动态 token/s','变化','间隔 P95 ms','前向','计算位置'],[full,short].flatMap(({M,retry})=>Object.entries(kinds).map(([k,name])=>{
 const {base:b,adaptive:v}=M[k];return [name+' · 最多 '+(retry?3:7)+' 步',pair(f(b.tps),f(v.tps)),gain(v.gain),pair(f(b.p95Gap),f(v.p95Gap)),pair(b.steps,v.steps),pair(b.positions,v.positions)];
})));
html.push('<aside><a href="cpu/paired.log">CPU 逐批记录</a>　<a href="packed3/results.json">Packed 三步结果</a>　以下章节均为首次对照。</aside>');
html.push('<h2>02　候选的成本与收益</h2>');
table(['执行路径','有候选 / 机会','首猜命中','通过 / 提议 token','新加位置','整轮接受净增','预测 ms','其中取向量 ms'],all.map(({name,v,d})=>
 [name,v.hints+' / '+v.opps,v.newHit,v.verified+' / '+v.offered,v.extra,d.totalAcceptedChange,f(v.headMs),f(v.copyMs)]));
html.push('<aside>预测计时覆盖取向量、CPU 查询和决策，CPU 在归一化前保留向量的拷贝计入整轮。Packed 原先在这些位置没有普通候选。新加位置只统计本次预测超过原链长度的部分。后续路径会改变，全程净增量和直接通过数可能不同。</aside>');
table(['实际提议长度','1','2','3','4–6','7','8–14','15'],all.map(({name,v})=>{
 const sum=(a,b)=>Array.from({length:b-a+1},(_,i)=>v['d'+(a+i)]).reduce((x,y)=>x+y,0);
 return [name,v.d1,v.d2,v.d3,sum(4,6),v.d7,sum(8,14),v.d15];
}));
table(['执行路径','节省前向','前向减少 / 增加批数','两轮都更快 / 更慢批数','配对重采样中间 95%'],all.map(({name,d})=>
 [name,d.stepsSaved,d.fewer+' / '+d.more,d.bothFaster+' / '+d.bothSlower,d.interval.map(pct).join(' 至 ')]));
html.push('<aside>同一题或同一并发批的两次时间取均值，再以题或批为单位配对重采样 10,000 次。仅反映题目构成的影响，无法消除机器速度变化。</aside><h2>03　不同并发与输入分组</h2>');
table(['混合批次 token/s','1 路','2 路','4 路','8 路'],all.filter(r=>r.k==='mixed').map(({name,b,v})=>
 [name,...[1,2,4,8].map(n=>pair(f(b['tps'+n]),f(v['tps'+n])))]));
for(const {name,b,v} of all){
 html.push('<details><summary>'+name+'　首字和完成时间中位数</summary>');
 table(['分组','题数','首字 ms','完成 ms'],[['short','短问'],['long','长问'],['medium','中等长度'],['brief','简答'],['hit','私有前缀命中'],['miss','无私有前缀命中'],['repeat','额外重复']].map(([key,label])=>[label,b[key+'Count'],...['First','End'].map(t=>b[key+'Count']?pair(f(b[key+t]),f(v[key+t])):'—')]));
 html.push('</details>');
}
html.push('<h2>04　资源与日志</h2>');
table(['后端','原始日志','墙钟秒','CPU 秒','私有 MiB','工作集 MiB','整卡 MiB','时钟 MHz','温度 °C'],env);
html.push('<aside>时间和内存含初始化，点击整卡峰值可看采样。CPU 路径的整卡数据只作背景。频率中位数和温度最大值取显存大于 2,000 MiB 且功率大于 40 W 的样本，峰值可能漏采。</aside><h2>05　逐题单路结果</h2><aside>按后端展示原输出，达到输出上限的回答可能不完整。首次输出行为以日志为准。</aside>');
for(let i=0;i<32;i++){
 html.push('<details><summary>'+i+'　'+esc(set[i][6])+'</summary>');
 const rows=all.filter(r=>r.k==='solo');
 table(['路径','token','停止','完整前向','直接验证通过','平均总耗时 ms'],rows.map(({id,name,d,runs})=>{
  const q=d.rows[i],r=runs.map(a=>a.solo.groups[i]);
  return [name,q.tokens,raw[id][i][6],pair(r[0].steps,r[1].steps),q.verified,pair(f(q.baseUs/1000),f(q.adaptiveUs/1000))];
 }));
 for(const {id} of rows){
  let s=raw[id][i][14];try{s=JSON.parse(s)}catch{}
  html.push('<small>'+names[id]+'</small><article>'+esc(s)+'</article>');
 }
 html.push('</details>');
}
html.push('</html>');
const s=html.join('\n');
assert(!/NaN|undefined|Infinity/.test(s));assert.equal(s.match(/<article>/g).length,96);
fs.writeFileSync(root+'/report.html',s);
