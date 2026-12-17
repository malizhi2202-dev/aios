const fs=require('fs'),assert=require('assert/strict');
const root=process.argv[2]||'output/cpu-route';
const s=JSON.parse(fs.readFileSync(root+'/fresh-summary.json'));
const qs=fs.readFileSync(s.set,'utf8').trim().split(/\r?\n/).slice(1).map(l=>l.split('\t'));
const labels={main:'main',flow:'上版 flow',lean:'上轮组合 lean',route:'逐矩阵选择'};
const arms=Object.keys(labels),widths=[1,4,8,48,64];
const esc=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const cell=(a,c)=>s.cells.find(v=>v.arm===a&&v.c===c);
const f=(x,d=2)=>x==null?'—':x.toFixed(d);
const pct=(v,b)=>{const p=100*(v/b-1);return (p>0?'+':'')+f(p)+'%'};
const delta=(v,b)=>'<span class="'+(Math.abs(v/b-1)<.01?'flat':v>b?'up':'down')+'">'+pct(v,b)+'</span>';
const table=(heads,rows)=>'<div class="wrap"><table><thead><tr>'+heads.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const max=c=>Math.max(...s.cells.filter(x=>x.c===c).map(r=>r.tps));
const panel=base=>table(['方案',...widths.map(c=>c+' 路'),'工作集峰值'],arms.map(a=>[labels[a],
 ...widths.map(c=>{
   const r=cell(a,c);if(!r)return '—';
   const b=cell(base,base==='main'?Math.min(c,8):c);
   return '<a href="#c'+c+'">'+f(r.tps)+'</a> '+(a===base?'':delta(r.tps,b.tps))+'<div class="bar" style="width:'+f(r.tps/max(c)*100)+'%"></div>';
 }),f(Math.max(...s.resources.filter(r=>r.arm===a).map(r=>r.peak))/2**30)+' GiB']));
const out=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Qwen3-4B · CPU 逐层矩阵内核实测</title>',
'<style>body{font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;max-width:1450px;margin:auto;padding:2.5%;background:#f1f5f8;color:#152b3e}header,section,details{background:white;border-radius:13px;padding:1.25em;margin-bottom:1.2em}header{background:#142f43;color:#f2fafb;border-left:7px solid #248b87}h1,h2,p{margin:.4em 0}h1{font-size:1.6em}h2{font-size:1.3em}table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;white-space:nowrap}td,th{text-align:right;padding:.55em;border-bottom:1px solid #e3ebef}td:first-child,th:first-child{text-align:left}th{background:#ecf4f6;color:#304960}tr:hover{background:#f1f8fb}.wrap{overflow:auto}.bar{background:#2e788c;height:3px;border-radius:2px;margin-top:4px}.up{color:#007053}.down{color:#b03336}.flat{color:#5e7080}span{font-size:.87em}a,summary{color:#135e77;font-weight:600}summary{cursor:pointer}details:target{outline:2px solid #2e788c}label{cursor:pointer;margin-right:1em}#flow:checked~.m,#main:checked~.f,#lean:checked~.m,#lean:checked~.f,#main:checked~.l,#flow:checked~.l{display:none}nav a{display:inline-block;margin:0 .8em .4em 0}</style>',
'<header><h1>Qwen3-4B · CPU 逐层矩阵内核实测</h1><p>0024　Q4_K_M　FP16 KV　12 线程　AVX-512 VNNI</p><p>'+s.setCompared+' 条输出对照，'+s.mismatches.length+' 条差异。32 道新题，每档四轮，每组依次占据四种不同执行顺位。</p></header>',
'<section><h2>全程吞吐 · token/s</h2><p>点击数字查看分轮吞吐和延迟。条长按同一列最大值计算。main 仅支持 8 路，48、64 路相对 main 的百分比包含扩容收益。比较本轮改动可切换到上版。</p>',
'<input type="radio" id="main" name="base" checked><label for="main">对比 main</label><input type="radio" name="base" id="flow"><label for="flow">对比上版 flow</label><input type="radio" name="base" id="lean"><label for="lean">对比上轮组合 lean</label>',
'<div class="m">'+panel('main')+'</div><div class="f">'+panel('flow')+'</div><div class="l">'+panel('lean')+'</div><p>吞吐为总生成量除以四轮总时间，含输入、补入和收尾。工作集为每个进程的全阶段峰值。所有版本依次测量，各自先预热。</p></section>'];
for(const c of widths){
 const group=arms.map(a=>cell(a,c)).filter(Boolean),m=cell('main',Math.min(c,8)),b=cell('flow',c);
 out.push('<details id="c'+c+'"><summary>'+c+' 路 · 每轮 '+group[0].n+' 条请求 · '+group[0].t+' 个输出 token</summary><p>延迟单位毫秒，从提交起算。短、长输出分别按上限 16、64 分组。前向和计算位置为每轮值。</p>');
 out.push(table(['方案','轮 1','轮 2','轮 3','轮 4','相对 main 四轮','相对 flow 四轮','前向','位置','首字 P95','完成 P95','短完成 P95','长完成 P95','逐词间隔 P95','输入命中'],group.map(r=>{
   assert.equal(m.t,r.t);assert.equal(r.n,m.n);
   const by=t=>r.rounds.map((x,i)=>delta(x,t.rounds[i])).join(' / ');
   return [labels[r.arm],...r.rounds.map(x=>f(x)),by(m),by(b),r.forwards,r.positions,...[r.latency.ttft95,r.latency.p95,r.short.p95,r.long.p95,r.latency.gap95].map(x=>f(x,1)),r.hits];
 })));
 out.push('<p>满槽段从计时开始到最后一个满槽步骤结束，计入输入。槽位占满时也可能有请求等待计算。不同路数的满槽段长度不同，整队列收益以上方全程吞吐为准。</p>');
 out.push(table(['方案','满槽步数','满槽输出','满槽秒数','满槽时间占比','满槽 token/s','收尾 token/s'],group.map(r=>{
    const a=r.loaded;
    return [labels[r.arm],a.steps,a.tokens,f(a.seconds),f(a.share*100,1)+'%',f(a.tps),f(a.tailTps)];
 })));
 const cand=cell('route',c);
 out.push('<p>按轮对照逐矩阵选择。正值代表吞吐提高。胜场按未舍入的同轮吞吐计算，四轮全胜仍需结合最小增幅判断。满槽段仅与同路数对比。</p>');
 out.push(table(['基线','范围','第 1 轮','第 2 轮','第 3 轮','第 4 轮','合并','胜场'],[m,b,cell('lean',c)].flatMap(ref=>
    (ref.c===c?['全程','满槽']:['全程']).map(k=>{
      const x=k==='全程'?cand:cand.loaded,y=k==='全程'?ref:ref.loaded;
      return [labels[ref.arm]+' '+ref.c+' 路',k,...x.rounds.map((t,i)=>delta(t,y.rounds[i])),delta(x.tps,y.tps),x.rounds.filter((t,i)=>t>y.rounds[i]).length+'/4'];
    }))));
 out.push('<p>根据实际逐步位置数和固定选择表重放，每轮按矩阵计数。流式融合在 Gate 行记一次，Up 对应步骤沿用同一融合决策。下表只计分派决策，未对计时程序插桩。</p>');
 out.push(table(['矩阵','默认','Q4 宽 6','Q4 宽 8','Q6 切换','流式融合'],cand.switches.map((h,i)=>[['Q','K','V','O','Gate','Up','Down'][i],...[0,6,8,16,32].map(k=>h[k]||0)])));
 out.push('<details><summary>按场景、长度和缓存命中比较</summary><p>延迟单位毫秒。各格为首字 P95 / 完成 P95 / 活跃单路 token/s。活跃单路速度为该组输出总数除以各请求从提交到完成的时长之和。</p>');
 const time=x=>x.count?[x.ttft95,x.p95,x.perBusySlot].map(v=>f(v,1)).join(' / '):'—';
 const rows=[['全部',...group.map(timeRow=>time(timeRow.latency))]];
 for(const [name,key] of [['未命中','cold'],['前缀命中','cached'],['首轮题目','firstCycle'],['重复题目','otherCycles']])rows.push([name,...group.map(x=>time(x[key]))]);
 for(const [name,key] of [['上限','byLimit'],['场景','byScene']])for(const k of Object.keys(cand[key]))rows.push([name+' '+esc(k),...group.map(x=>time(x[key][k]))]);
 out.push(table(['分组',...group.map(r=>labels[r.arm])],rows)+'</details>');
 out.push('<details><summary>逐题完成时间 P95</summary>'+table(['原题','输入','输出','停止',...group.map(r=>labels[r.arm])],qs.map((q,i)=>[esc(q[6]),s.inputs[i][1],s.inputs[i][2],s.inputs[i][3]?'EOS':'上限',...group.map(r=>f(r.perQuestion[i].p95,1))]))+'</details></details>');
}
out.push('<section><h2>记录</h2><nav>'+arms.map(a=>'<a href="fresh/'+a+'.log">'+labels[a]+'</a>').join('')+'<a href="calibration.tsv">校准记录</a><a href="fresh/events.txt">进程起止</a><a href="fresh/order.tsv">顺序</a><a href="fresh.csv">资源采样</a><a href="fresh/set.tsv">题集</a><a href="fresh-summary.json">完整统计</a></nav></section>',
'<script>function openRow(){const node=document.getElementById(location.hash.slice(1));if(node&&node.tagName==="DETAILS"){node.open=true;node.scrollIntoView()}}window.onhashchange=openRow;openRow()</script></html>');
const html=out.join('\n');assert(!/undefined|NaN/.test(html));
fs.writeFileSync(root+'/report.html',html,{flag:'wx'});
