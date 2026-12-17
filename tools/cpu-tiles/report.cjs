const fs=require('node:fs'),assert=require('node:assert/strict');
const root=process.argv[2]||'output/cpu-tiles';
const {output,cell,delta,f,s}=require('./stats.cjs'),{arms,small}=require('./plan.cjs');
const g=JSON.parse(fs.readFileSync(root+'/transfer-summary.json'));
const widths=[1,4,8,48,64];
const names={main:'main',route:'A · 上版逐层',off:'同程序关闭',att:'只选注意力',ffn:'只选 FFN',shape:'B · 形状',learn:'C · 在线选择',share:'B + 临时共享',joint:'C + 可选共享'};
const ask=fs.readFileSync(s.set,'utf8').trim().split(/\r?\n/).slice(1).map(l=>l.split('\t')[6]);
const esc=t=>t.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const table=(h,rows)=>'<div class="scroll"><table><thead><tr>'+h.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const sign=d=>'<span class="'+(Math.abs(d)<1?'sub':d>0?'up':'down')+'">'+(d>0?'+':'')+f(d)+'%</span>';
const comp=d=>d?sign(d[0])+' <small>'+d[1]+'/4</small>':'—';
const get=(arm,c)=>output.find(x=>x.arm===arm&&x.c===c);
const panel=(base,k)=>table(['方案',...widths.map(c=>c+' 路')],arms.map(a=>[names[a],...widths.map(c=>{
 const x=get(a,c);if(!x)return '—';
 const best=Math.max(...output.filter(r=>r.c===c).map(v=>v[k]));
 return '<a href="#w'+c+'">'+f(x[k])+'</a> '+(a===base?'':comp(x[k+'_'+base]))+'<div class="bar" style="width:'+f(x[k]/best*100)+'%"></div>';
})]));
const out=[`<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Q4 临时共享与选核实测</title>
<style>body{margin:auto;padding:2.5%;max-width:1420px;background:#edf2f4;color:#17313b;font:15px/1.6 "Segoe UI","Microsoft YaHei",sans-serif}
header,section,details{background:white;border-radius:12px;margin-bottom:1em;padding:1.2em}header{background:#143141;color:white;border-top:6px solid #31af9c}h1,h2,p{margin:.35em 0}h1{font-size:1.55em}h2{font-size:1.2em}a,summary{color:#076276;cursor:pointer;font-weight:600}header a{color:#a0ebe2}nav a{margin-right:1em;display:inline-block}
.scroll{overflow:auto;margin:1em 0}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}th,td{padding:.55em .7em;text-align:right;border-bottom:1px solid #e4ebee}th{background:#edf3f6;color:#2d5364}td:first-child,th:first-child{text-align:left}tr:hover{background:#f3faf8}.bar{height:3px;background:#50898c;margin-top:4px}select{font:inherit;color:#10394e;padding:.45em;margin-right:1em}span,small{font-size:.86em}.sub,small{color:#546d76}.up{color:#067051}.down{color:#b4442a}details:target{outline:2px solid #309286}section details{padding:0}</style>`,
'<header><h1>Q4 临时共享与按矩阵特征选核</h1><p>Windows CPU　Qwen3-4B　四轮轮换　'+s.setCompared+' 条生成对照一致</p><nav><a href="#groups">分项效果</a><a href="#reuse">共享</a><a href="#small">0.6B 迁移</a><a href="#raw">原始数据</a></nav></header>',
'<section><h2>4B 总吞吐 · token/s</h2><p>每格依次展示合并速度、相对变化与同轮胜场。点击速度查看分轮详情。main 仅支持 8 路，48、64 路的全程百分比以同队列 main 8 路为基线，包含扩容收益。满槽段仅同并发比较。</p>',
'<label>对照 <select id="base">'+['route','main','off','shape','learn'].map(a=>'<option value="'+a+'">'+names[a]+'</option>').join('')+'</select></label><label>范围 <select id="range"><option value="all">全程</option><option value="full">满槽</option></select></label>'];
for(const b of ['route','main','off','shape','learn'])for(const k of ['all','full'])out.push('<div data-key="'+b+k+'" '+(b+k==='routeall'?'':'hidden')+'>'+panel(b,k)+'</div>');
out.push('</section><section id="groups"><h2>注意力与 FFN 的独立效果</h2><p>四组使用同一程序。相对关闭组列出全程吞吐变化。最后一列用每轮平均毫秒衡量两者同时开启比两项单独节省之和多省的时间，负值表示少省。</p>');
out.push(table(['并发','关闭','仅注意力','仅 FFN','两项同时开启 B','额外节省 ms'],widths.map(c=>{
 const [o,a,b,x]=['off','att','ffn','shape'].map(k=>get(k,c));
 return [c,f(o.all),...[a,b,x].map(r=>f(r.all)+' '+comp(r.all_off)),f(1000*cell('shape',c).t*(1/a.all+1/b.all-1/o.all-1/x.all))];
})));
out.push('</section><section id="reuse"><h2>临时共享是否省时</h2><p>按逐步计算位置重放 Q4 分块，估算每轮 16×256 块的解包访问量。已核对实际分派计数。硬件缓存和 DRAM 字节流量未测。在线试验组允许选择共享，次数含探索。</p>');
out.push(table(['并发','B 解包次数','共享后','减少','B + 共享较 B','C + 可选共享较 C','在线共享调用 / 四轮'],widths.map(c=>{
 const p=cell('share',c).passes,r=get('joint',c);
 return [c,...p.counts.map(v=>v.toLocaleString('en-US')),f(p.saved)+'%',comp(get('share',c).all_shape),comp(r.all_learn),r.actions[4]+r.actions[5]];
})));
out.push('</section>');
for(const c of widths){
 const rows=output.filter(x=>x.c===c),a=cell('route',c);
 out.push('<details id="w'+c+'"><summary>'+c+' 路 × '+a.n+' 请求 · 每轮 '+a.t+' 个生成 token</summary><p>增益保留率为相对 main 多出的吞吐除以上版 A 相对 main 多出的吞吐。满槽从开始计时至最后一个满槽步骤结束。首字及完成 P95 为秒。</p>');
 out.push(table(['方案','第 1 轮','第 2 轮','第 3 轮','第 4 轮','较 A 最差 / 最佳','保留率','满槽步 / 总步','满槽秒','满槽速度','首字 P95','完成 P95'],rows.map(x=>{
    const r=cell(x.arm,c);
    return [names[x.arm],...r.rounds.map(f),sign(x.all_route[2])+' / '+sign(x.all_route[3]),f(x.retained)+'%',r.loaded.steps+' / '+r.forwards,f(r.loaded.seconds),f(r.loaded.tps),f(x.first95),f(x.end95)];
 })));
 out.push(table(['方案','满槽 1','满槽 2','满槽 3','满槽 4','满槽较 A','满槽较关闭','满槽较 B','满槽较 C'],rows.map(x=>[names[x.arm],...cell(x.arm,c).loaded.rounds.map(f),...['route','off','shape','learn'].map(b=>x.arm===b?'—':comp(x['full_'+b]))])));
 const latency=x=>x.count?[x.ttft95,x.p95,x.gap95].map(v=>v==null?'—':f(v)).join(' / '):'—';
 const dist=[['全部',...rows.map(x=>latency(cell(x.arm,c).latency))]];
 for(const [k,n] of [['cold','未命中'],['cached','命中'],['firstCycle','首批'],['otherCycles','后续重复']])dist.push([n,...rows.map(x=>latency(cell(x.arm,c)[k]))]);
 for(const k of ['byScene','byLimit'])for(const t of Object.keys(a[k]))dist.push([esc(t),...rows.map(x=>latency(cell(x.arm,c)[k][t]))]);
 out.push('<details><summary>长短、缓存及场景分组，首字 / 完成 / 逐词间隔 P95 毫秒</summary>'+table(['组',...rows.map(x=>names[x.arm])],dist)+'</details>');
 out.push('<details><summary>逐题完成 P95 毫秒</summary>'+table(['原题','输入','生成','停止',...rows.map(x=>names[x.arm])],ask.map((q,i)=>[esc(q),s.inputs[i][1],s.inputs[i][2],s.inputs[i][3]?'EOS':'上限',...rows.map(x=>f(cell(x.arm,c).perQuestion[i].p95))]))+'</details></details>');
}
out.push('<section id="small"><h2>第二款模型 · Qwen3-0.6B Q4_K_M</h2><p>单独的通用 GGUF 路径，分别使用固定输出长度，包含 EOS 后继续生成。以同一通用程序关闭策略作对照。两轮 '+g.pairs+' 条对照的 token 序列一致。此表只列全程速度，不与 4B 横比。</p>');
out.push(table(['方案','并发','正序','逆序','合并','较关闭','首字 P95 ms','完成 P95 ms'],g.cells.map(r=>[names[r.arm],r.c,...r.rounds.map(f),f(r.tps),sign(r.change),f(r.first95),f(r.end95)])));
out.push('</section><section id="raw"><h2>原始数据</h2>');
for(const [k,list] of [['fresh',arms],['transfer',small]])out.push('<nav>'+(k==='fresh'?'4B　':'0.6B　')+[...list.map(x=>[x+'.log',names[x]]),['order.tsv','顺序'],['events.txt','进程'],['set.tsv','题目']].map(([p,n])=>'<a href="'+k+'/'+p+'">'+n+'</a>').join('')+'<a href="'+k+'-summary.json">统计</a></nav>');
out.push('</section><script>const by=id=>document.getElementById(id);function show(){const k=by("base").value+by("range").value;document.querySelectorAll("[data-key]").forEach(x=>x.hidden=x.dataset.key!==k)}by("base").onchange=by("range").onchange=show;function jump(){const n=by(location.hash.slice(1));if(n&&n.tagName==="DETAILS"){n.open=true;n.scrollIntoView()}}window.onhashchange=jump;jump();show()</script></html>');
const html=out.join('\n');assert(!/undefined|NaN|Infinity/.test(html));
fs.writeFileSync(root+'/report.html',html,{flag:'wx'});
