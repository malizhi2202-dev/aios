const fs=require('fs'),assert=require('assert/strict');
const root=process.argv[2]||'output/cpu-pipe';
const s=JSON.parse(fs.readFileSync(root+'/fresh-summary.json'));
const qs=fs.readFileSync(s.set,'utf8').trim().split(/\r?\n/).slice(1).map(l=>l.split('\t'));
const labels={main:'main',flow:'上版 flow',cache:'仅常驻缓存',dynamic:'仅动态分块',stream:'仅流式融合',all:'三项组合',lean:'动态分块 + 融合'};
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
const out=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Qwen3-4B · CPU FFN 分项实测</title>',
'<style>body{font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;max-width:1450px;margin:auto;padding:2.5%;background:#f1f5f8;color:#152b3e}header,section,details{background:white;border-radius:13px;padding:1.25em;margin-bottom:1.2em}header{background:#142f43;color:#f2fafb;border-left:7px solid #248b87}h1,h2,p{margin:.4em 0}h1{font-size:1.6em}h2{font-size:1.3em}table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;white-space:nowrap}td,th{text-align:right;padding:.55em;border-bottom:1px solid #e3ebef}td:first-child,th:first-child{text-align:left}th{background:#ecf4f6;color:#304960}tr:hover{background:#f1f8fb}.wrap{overflow:auto}.bar{background:#2e788c;height:3px;border-radius:2px;margin-top:4px}.up{color:#007053}.down{color:#b03336}.flat{color:#5e7080}span{font-size:.87em}a,summary{color:#135e77;font-weight:600}summary{cursor:pointer}details:target{outline:2px solid #2e788c}label{cursor:pointer;margin-right:1em}#flow:checked~.m,#main:checked~.f{display:none}nav a{display:inline-block;margin:0 .8em .4em 0}</style>',
'<header><h1>Qwen3-4B · CPU FFN 分项实测</h1><p>0023　Q4_K_M　FP16 KV　12 线程　AVX-512 VNNI</p><p>'+s.setCompared+' 条输出对照，'+s.mismatches.length+' 条差异。32 道新题，每档正反两轮。</p></header>',
'<section><h2>全程吞吐 · token/s</h2><p>点击数字查看分轮吞吐和延迟。条长按同一列最大值计算。main 仅支持 8 路，48、64 路相对 main 的百分比包含扩容收益。比较本轮改动可切换到上版。</p>',
'<input type="radio" id="main" name="base" checked><label for="main">对比 main</label><input type="radio" name="base" id="flow"><label for="flow">对比上版 flow</label>',
'<div class="m">'+panel('main')+'</div><div class="f">'+panel('flow')+'</div><p>吞吐为总生成量除以两轮总时间，含输入、补入和收尾。工作集为每个进程的全阶段峰值。所有版本依次测量，各自先预热。</p></section>'];
for(const c of widths){
 const group=arms.map(a=>cell(a,c)).filter(Boolean),m=cell('main',Math.min(c,8)),b=cell('flow',c);
 out.push('<details id="c'+c+'"><summary>'+c+' 路 · 每轮 '+group[0].n+' 条请求 · '+group[0].t+' 个输出 token</summary><p>延迟单位毫秒，从提交起算。短、长输出分别按上限 16、64 分组。前向和计算位置为每轮值。</p>');
 out.push(table(['方案','正序','反序','相对 main 两轮','相对 flow 两轮','前向','位置','首字 P95','完成 P95','短完成 P95','长完成 P95','逐词间隔 P95','输入命中'],group.map(r=>{
   assert.equal(m.t,r.t);assert.equal(r.n,m.n);
   const by=t=>r.rounds.map((x,i)=>delta(x,t.rounds[i])).join(' / ');
   return [labels[r.arm],...r.rounds.map(x=>f(x)),by(m),by(b),r.forwards,r.positions,...[r.latency.ttft95,r.latency.p95,r.short.p95,r.long.p95,r.latency.gap95].map(x=>f(x,1)),r.hits];
 })));
 out.push('<p>满槽段从计时开始到最后一个满槽步骤结束，计入输入。槽位占满时也可能有请求等待计算。不同路数的满槽段长度不同，整队列收益以上方全程吞吐为准。</p>');
 out.push(table(['方案','满槽步数','满槽输出','满槽秒数','满槽时间占比','满槽 token/s','收尾 token/s'],group.map(r=>{
    const a=r.loaded;
    return [labels[r.arm],a.steps,a.tokens,f(a.seconds),f(a.share*100,1)+'%',f(a.tps),f(a.tailTps)];
 })));
 out.push('<p>用每步位置数重放动态分块决策。按相同步骤配对，表内时间是每轮各组步骤的合计毫秒，包含其他算子。正数表示省时。未改变分块的步骤若也有差异，需考虑机器状态、分派和编译差异。</p>');
 out.push(table(['开启动态分块前 → 后','步骤','次数','开启前','开启后','节省毫秒'],[['flow','dynamic'],['stream','lean']].flatMap(([a,k])=>
  ['changed','same'].map(t=>{
    const x=cell(a,c).shape[t],y=cell(k,c).shape[t];assert.equal(x.count,y.count);
    return [labels[a]+' → '+labels[k],t==='changed'?'改变分块':'原分块',x.count,f(x.ms,1),f(y.ms,1),f(x.ms-y.ms,1)];
  }))));
 out.push('<details><summary>逐题完成时间 P95</summary>'+table(['原题','输入','输出','停止',...group.map(r=>labels[r.arm])],qs.map((q,i)=>[esc(q[6]),s.inputs[i][1],s.inputs[i][2],s.inputs[i][3]?'EOS':'上限',...group.map(r=>f(r.perQuestion[i].p95,1))]))+'</details></details>');
}
out.push('<section><h2>记录</h2><nav>'+arms.map(a=>'<a href="fresh/'+a+'.log">'+labels[a]+'</a>').join('')+'<a href="fresh/order.tsv">顺序</a><a href="fresh.csv">资源采样</a><a href="fresh/set.tsv">题集</a><a href="fresh-summary.json">完整统计</a></nav></section>',
'<script>function openRow(){const node=document.getElementById(location.hash.slice(1));if(node&&node.tagName==="DETAILS"){node.open=true;node.scrollIntoView()}}window.onhashchange=openRow;openRow()</script></html>');
const html=out.join('\n');assert(!/undefined|NaN/.test(html));
fs.writeFileSync(root+'/report.html',html,{flag:'wx'});
