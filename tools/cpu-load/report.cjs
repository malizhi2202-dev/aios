const fs=require('node:fs'),assert=require('node:assert/strict');
const root=process.argv[2]||'output/cpu-load',s=JSON.parse(fs.readFileSync(root+'/summary.json','utf8'));
const qs=fs.readFileSync(s.set,'utf8').trim().split(/\r?\n/).slice(1).map(r=>r.split('\t'));
const escape=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const n=(v,d=2)=>v==null?'—':v.toFixed(d),int=v=>n(v,0);
const p=v=>(v>0?'+':'')+n(v)+'%';
const delta=(v,r)=>v/r*100-100;
const table=(keys,rows)=>'<div class="scroll"><table><thead><tr>'+keys.split('|').map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const name=r=>[r.c,r.w,r.d].join(' / ')+(r.p?' 计价':'');
const link=r=>'<a href="#case-'+r.i+'">'+name(r)+'</a>';
const grid=s.cells.filter(r=>r.n===32),loads=s.cells.filter(r=>r.n>32).sort(byLoad),base=loads.filter(r=>r.c===r.w);
function byLoad(a,b){return a.c-b.c||a.w-b.w||a.d-b.d;}
const count=loads[0].n,code=s.set.split('/').at(-1).slice(0,4);
const best=base.reduce((a,b)=>b.tps>a.tps?b:a),top=loads.reduce((a,b)=>b.tps>a.tps?b:a);
const by=(a,b)=>a.c-b.c||a.w-b.w||a.p-b.p||a.d-b.d;
const versus=r=>s.cells.find(b=>b.c===r.c&&b.w===b.c&&b.n===r.n)||r;
const row=r=>{
 const b=versus(r);
 return [link(r),r.f,r.f-b.f,n(r.tps),b===r?'基准':p(delta(r.tps,b.tps)),...r.details.map(z=>n(z.tps)),r.pos,
 r.full.proposed,r.full.accepted,n(r.full.tps),int(r.latency.ttft95),int(r.latency.gap95),int(r.latency.p95)];
};
const detailed=arr=>table('并发 / 宽度 / 链长|前向|次数差|总吞吐|同并发变化|顺序轮|反序轮|计算位置|满载提议|满载采纳|满载吞吐|首字 P95|间隔 P95|完成 P95',arr.slice().sort(by).map(row));
let html=`<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen3-4B CPU 并发与预测链 · ${code}</title>
<style>
*{box-sizing:border-box}body{background:#f2f5f6;color:#132930;font:15px/1.7 "Segoe UI","Microsoft YaHei",sans-serif;margin:0}header{background:#10363b;color:white;padding:38px max(4vw,20px)}header a{color:#94e3d6}h1,h2,p{margin:.45em 0}h1{line-height:1.32;font-size:clamp(1.5rem,3vw,2.6rem)}h2{font-size:1.32rem}header small{letter-spacing:.14em;color:#add4cf}main{margin:auto;max-width:1500px;padding:10px max(2vw,14px) 70px}section,details{margin:18px 0;background:white;border-radius:12px;padding:clamp(12px,2vw,26px);box-shadow:0 2px 7px #13343b0b}summary{cursor:pointer;color:#0b505a;font-size:16px;font-weight:600}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:8px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid #dde7ea}td:first-child,th:first-child{text-align:left}th{color:#36575e;background:#e8eff1}tr:hover td{background:#edf7f4}a{color:#11605c;text-decoration:underline;text-underline-offset:3px}p{max-width:100ch}b{color:#007664}header b{color:#83eed1}.bars{min-width:520px;max-width:950px;margin:18px 0}.bars div{display:grid;grid-template-columns:60px 1fr 160px;align-items:center;gap:12px;margin:9px 0}.bars span{display:block;background:#1a7972;border-radius:3px;height:17px}.bars strong{font-variant-numeric:tabular-nums}button{padding:7px 18px;border:1px solid #adcbcd;background:white;color:#10363b;cursor:pointer}button[aria-pressed=true]{background:#10363b;color:white}small{color:#526973}details:target{outline:2px solid #188571}td.prompt{max-width:36em;white-space:normal;text-align:left}
</style></head><body><header id="top"><small>AIOS &nbsp; / &nbsp; CPU &nbsp; / &nbsp; ${code}</small>
<h1>并发从 8 路到 64 路，预测链值得加宽吗？</h1>
<p>Qwen3-4B-Instruct-2507 Q4_K_M &nbsp; · &nbsp; 12 线程 &nbsp; · &nbsp; 每种条件正反两轮</p>
<p>${count} 请求组实测最高 <b>${n(top.tps)} token/s</b>，并发 ${top.c}，验证宽度上限 ${top.w}。同一新题集共比对 ${s.checked} 条请求，有 ${s.mismatches.length} 条与单路参考不同。</p>
<a href="#load">持续补入</a>　<a href="#grid">交叉实验</a>　<a href="#tail">延迟</a>　<a href="#detail">逐题与原始日志</a>　<a href="summary.json">汇总数据</a></header><main>
<section id="load"><h2>固定 ${count} 个请求，改变并发上限</h2>
<p>下图将解码宽度上限设为并发数。横向比较同一口径，条末为两轮合计吞吐和相对 8 路的变化。只在收尾阶段有额外解码空位。</p>
<nav><button type="button" aria-pressed="true" data-k="all">全程</button><button type="button" aria-pressed="false" data-k="roll">持续补入</button><button type="button" aria-pressed="false" data-k="lane">每路折算</button></nav>
<div class="scroll"><div class="bars" id="bars"></div></div>
${table('并发 / 宽度 / 链长|总吞吐|相对 8 路|每路折算|持续补入吞吐|补入段输出|补入段前向|补入段混合步|收尾吞吐|首字中位|完成 P95',base.map(r=>[link(r),n(r.tps),p(delta(r.tps,base[0].tps)),n(r.lane),n(r.rolling.tps),r.rolling.t,r.rolling.f,r.rolling.mixed,n(r.tail.tps),int(r.latency.ttft),int(r.latency.p95)]))}
<p>全程从首次提交开始，含输入处理、持续补入和最后收尾。满载包含初始填充。持续补入只统计已有请求完成、且补齐后仍有指定并发数的步骤。该窗口的输出量会因调度变化，主比较采用等量任务全程计时。每路折算为全程总吞吐除以并发上限。</p>
<h2>${count===96?'同并发下，改变加宽后的预测链长度':'同并发下，按预计用时给预测位置计价'}</h2>
${detailed(loads)}
<p>各表吞吐单位为 token/s，时间单位为毫秒。前向和验证计数为单轮值，正反两轮重复核对。次数差、吞吐变化均相对同并发下宽度上限等于并发数的一行。64 路没有额外测试宽度。</p>
<h2>同并发加宽后，收益来自哪里？</h2>
${table('并发 / 宽度 / 链长|全程少做前向|满载前向变化|满载隐藏提议|满载隐藏采纳|满载其他采纳|位置变化|平均每步变化|吞吐变化',loads.filter(r=>r.w>r.c).map(r=>{
 const b=versus(r);
 return [link(r),b.f-r.f,r.full.f-b.full.f,r.full.offered,r.full.verified,r.full.accepted-r.full.verified,p(delta(r.pos,b.pos)),p(delta(r.t/r.tps/r.f,b.t/b.tps/b.f)),p(delta(r.tps,b.tps))];
}))}
<p>隐藏提议仅指整链模型选出的候选位置，其他采纳包括历史、模式匹配及普通预测。每步平均时间包含提交和提示处理。满载阶段的结束时刻可能随调度变化，前向次数与窗口内的实际输出量需一起看。</p>
</section>
<section id="grid"><h2>${count===96?'单路参考':'短程交叉实验'} · 各 32 个请求</h2>
<p>首列依次为并发数、最大解码位置数、单请求最大预测长度。计价组扣除扩宽的估计时间，未计价组按预测收益动态分配空位。实际每一步可以少用位置。单路作为逐题参考。</p>
${detailed(grid)}
<p>对比相同宽度和链长的两种计价策略时，观察满载提议与最终吞吐。短程实验的收尾占比更大，不能直接代替上面的长程实验。</p></section>
<section id="tail"><h2>长短请求与延迟</h2>
${table('并发 / 宽度 / 链长|短输出首字 P95|长输出首字 P95|短输出完成 P95|长输出完成 P95|补入首字 P95|补入完成 P95|间隔 P95|最大间隔|最大完成时间',loads.slice().sort(by).map(r=>[link(r),...[r.groups[16].ttft95,r.groups[64].ttft95,r.groups[16].p95,r.groups[64].p95,r.groups.refills.ttft95,r.groups.refills.p95,r.latency.gap95,r.latency.gapMax,r.latency.max].map(int)]))}
<p>短、长输出分别按生成上限 16 和 64 分组。首字及完成时间从实际提交开始，不含外部排队。单步可验证多个连续 token。重复使用 32 题，分位数仅描述本次运行。更详细分组在 summary.json 中。</p></section>
<section id="detail"><h2>逐题延迟和原始记录</h2><p>各条件点击展开。两轮的 token、停止原因、逐步活跃数及微秒时间戳见原始记录。相同题目的多次执行按中位数及 P95 展示。</p>
${table('轮次|总时长 s|进程 CPU 秒|峰值工作集 GiB|采样私有内存峰值 GiB|供电',s.resources.map(a=>[a.arm,n(a.wall),n(a.cpu),n(a.peak/2**30),n(a.privatePeak/2**30),a.power.join(' / ')]))}
</section>
`;

for(const r of s.cells.slice().sort((a,b)=>b.n-a.n||by(a,b))){
 const id=String(r.i).padStart(2,'0');
 html+=`<details id="case-${r.i}"><summary>${r.n} 请求　${name(r)}　·　${n(r.tps)} token/s</summary>
 <p><a href="first-${id}.txt">顺序轮日志</a>　<a href="reverse-${id}.txt">反序轮日志</a>　<a href="#top">回到顶部</a></p>
 <p>满载阶段 ${r.full.f} 次前向，收尾 ${r.tail.f} 次。全程共提议 ${r.proposed} 个位置，采纳 ${r.accepted} 个，其中隐藏状态候选提议 ${r.offered} 个，采纳 ${r.verified} 个。隐藏预测长度 1 至 7 的次数依次为 ${r.depths.slice(1,8).join('、')}。</p>
 ${table('题号|场景|原题|输入|输出|停止|样本|前缀命中|首字中位|完成中位|完成 P95|间隔 P95',r.perQuestion.map((a,i)=>[i,escape(qs[i][5]),escape(qs[i][6]),...s.reference[i],a.n,a.hits,int(a.ttft),int(a.p50),int(a.p95),int(a.gap95)]))}
 </details>`;
}
html+=`<footer>Windows CPU 宿主实验　·　<a href="sha256.txt">文件校验</a>　·　<a href="frozen.txt">冻结清单</a>　·　<a href="../../${s.set.split('/').at(-1)}">题集</a>　·　<a href="#top">回到顶部</a></footer></main>
<script>
const data=${JSON.stringify(base.map(r=>({c:r.c,all:r.tps,roll:r.rolling.tps,lane:r.lane})))};
function plot(k){
 const max=Math.max(...data.map(r=>r[k]));
 document.querySelector('#bars').innerHTML=data.map(r=>{
   const gain=(r[k]/data[0][k]-1)*100;
   return '<div><label>'+r.c+' 路</label><span style="width:'+r[k]/max*100+'%"></span><strong>'+r[k].toFixed(2)+'　'+(gain>0?'+':'')+gain.toFixed(1)+'%</strong></div>';
 }).join('');
 document.querySelectorAll('button').forEach(el=>el.setAttribute('aria-pressed',String(k===el.dataset.k)));
}
document.querySelectorAll('button').forEach(el=>el.onclick=()=>plot(el.dataset.k));
function jump(){const el=document.getElementById(location.hash.slice(1));if(el&&el.tagName==='DETAILS'){el.open=true;el.scrollIntoView();}}
window.addEventListener('hashchange',jump);plot('all');jump();
</script></body></html>`;
assert(!/undefined|NaN/.test(html));
fs.writeFileSync(root+'/report.html',html,{flag:'wx'});
console.log('best native',best.c,n(best.tps),'overall',name(top),n(top.tps));
