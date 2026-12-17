// Self-contained report. Every per-batch time is the average of the counterbalanced runs.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=process.argv[2]||'output/cpu-chain';
const d=JSON.parse(fs.readFileSync(path.join(dir,'summary.json'),'utf8'));
const q=fs.readFileSync(d.setPath,'utf8').trim().split(/\r?\n/).slice(1).map(l=>l.split('\t'));
const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const fix=(v,n=2)=>v.toFixed(n),sign=v=>(v>0?'+':'')+fix(v)+'%';
const rate=v=>'<b class="'+(v>=0?'pos':'neg')+'">'+sign(v)+'</b>';
const pair=(a,b)=>a+' <span>→</span> '+b;
const metric=(label,value)=>'<div><small>'+label+'</small><strong>'+value+'</strong></div>';
const table=(labels,rows,extra='')=>'<div class="scroll"><table class="'+extra+'"><thead><tr>'+labels.map(l=>'<th>'+l+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const names={n1:'单路',n2:'2 路',n4:'4 路',n8:'8 路',mixed:'混合'};
const list=Object.entries(d.stages);
assert.equal(list.length,5);
const report=table(['负载','每轮前向','节省','每轮计算位置','吞吐 token/s','速度变化','95% 区间'],list.map(([key,g])=>{
 const [a,b]=[g.phases[0].prior,g.phases[0].chain];
 return ['<a href="#'+key+'">'+names[key]+'</a>',pair(a.steps,b.steps),sign(g.all.savedPct),pair(a.positions,b.positions),pair(fix(g.all.prior.tps),fix(g.all.chain.tps)),rate(g.all.gain),g.spread.map(sign).join(' 至 ')];
}));
const latency=table(['负载','首字中位 ms','首字 P95 ms','相邻输出 P95 ms','完成时间 P95 ms','首轮 / 反向轮'],list.map(([key,g])=>{
 const a=g.all.prior,b=g.all.chain;
 return [names[key],...['ttft','ttft95','gap95','end95'].map(k=>pair(fix(a[k],1),fix(b[k],1))),g.phases.map(z=>sign(z.gain)).join(' / ')];
}));
const bar=(n,max)=>'<div class="meter"><div style="width:'+Math.min(100,n*100/max)+'%"></div></div>';
function details([key,g]){
 const w=Number(key.slice(1))||8;
 const a=g.phases[0].prior,b=g.phases[0].chain;
 const steps=table(['活跃请求','上版前向','选链前向','节省次数'],a.live.slice(0,w).map((n,i)=>[i+1,n+bar(n,a.steps),b.live[i]+bar(b.live[i],a.steps),n-b.live[i]]));
 const samples=table(['批次','场景和原题','输出数','完整前向','验证位置总数','批次速度','变化'],g.rows.map(r=>[
  r.batch, r.prompts.map(p=>'<details><summary>'+esc(q[p.id][5])+' · '+p.n+' 入 / '+p.out+' 出</summary><p>'+esc(q[p.id][6])+'</p></details>').join(''),r.tokens,
  pair(...r.modes.map(m=>m.steps)),pair(...r.modes.map(m=>m.pos)),pair(...r.us.map(t=>fix(r.tokens*1e6/t))),rate(r.gain)
 ]),'questions');
 return '<section id="'+key+'"><h2>'+names[key]+'　'+rate(g.all.gain)+'</h2><div class="metrics">'+
 metric('平均耗时下降的批次',g.faster+' / '+g.rows.length)+metric('前向减少 / 增加的批次',g.reduced+' / '+g.increased)+
 metric('每轮采纳 token',pair(a.accepted,b.accepted))+metric('每轮隐藏预测提议',pair(a.offered,b.offered))+
 '</div><h3>各次前向开始时的活跃请求数</h3>'+steps+
 '<h3>逐批对照</h3><p>以两轮平均完成时间比较，32 条请求中有 '+g.finish.all.slower+' 条变慢，其中 '+g.finish.all.slowerOver10pct.length+' 条增加超过 10%。展开场景查看原题。批次速度使用该批总输出数除以两轮平均批次耗时。</p>'+samples+'<a class="back" href="#top">返回总表 ↑</a></section>';
}
const styles=`
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#182d3b;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1260px;margin:auto;padding:3vw}header,section{padding:clamp(16px,3vw,36px);border-radius:16px;margin-bottom:20px;background:white}
header{background:#123645;color:white}h1{font-size:clamp(22px,3.5vw,36px);line-height:1.3;margin:14px 0}h2{font-size:21px;margin:0 0 9px}h3{margin-top:28px}
header p{color:#deefef}section p{color:#485f6d}header a{color:white}nav{display:flex;gap:18px;flex-wrap:wrap}a{color:#126a72;text-underline-offset:4px}.back{display:block;margin-top:18px}
.scroll{overflow:auto}table{border-collapse:collapse;min-width:100%;font-size:14px}
th,td{padding:12px 14px;text-align:right;white-space:nowrap;border-bottom:1px solid #dce5e8}
td:first-child,th:first-child{text-align:left}th{color:#334f5b;background:#edf4f5}tbody tr:hover{background:#f0f9f7}
span{color:#6f8896}.pos{color:#04765d}.neg{color:#ac452c}summary{color:#115e67;cursor:pointer;text-align:left}
.questions td:nth-child(2),.questions th:nth-child(2){white-space:normal;min-width:210px;max-width:440px;text-align:left}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px}.metrics>div{padding:15px;background:#f1f6f7;border-radius:9px}
small,strong{display:block}strong{font-size:20px;margin-top:5px}.meter{background:#e6eef0;height:5px;border-radius:6px;min-width:80px}.meter div{background:#20827e;height:100%;border-radius:6px}
@media print{section,header{padding:0}body{background:white}header,header p{background:white;color:#182d3b}nav,.back{display:none}tr{break-inside:avoid}.scroll{overflow:visible}table{font-size:10px}th,td{padding:5px}}
`;
const html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen3 CPU 整链验证实测</title><style>'+styles+'</style><main id="top">'+
 '<header><small>AIOS　/　dev　/　CPU　/　'+esc(path.basename(d.setPath))+'</small><h1>预测链能省几次前向，能快多少？</h1>'+
 '<p>Qwen3-4B-Instruct-2507 Q4_K_M · Ryzen 9 8945HX · 12 线程。每档使用同一套 32 题，正反两轮。'+d.matchedPairs+' 对记录的输入、输出 token 和停止原因一致，包含额外重放。</p><nav>'+
 list.map(([k])=>'<a href="#'+k+'">'+names[k]+'</a>').join('')+'<a href="summary.json">查看统计数据</a></nav></header>'+
 '<section><h2>上一版动态预测 → 按整条链的预期收益分配位置</h2>'+
 '<p>总吞吐按两轮输出总数除以整批计时时长之和。包含输入处理，排除加载、预热、额外重放。前向和位置按一轮列出。正数表示提速或节省，负数表示退步。</p>'+report+
 '<p>并发度是每批启动的请求数。请求完成后不补入新请求。混合组沿用原始批次，包含 1、2、4 和 8 路。区间由整批配对重采样得出，8 路仅有四个独立批次。</p></section>'+
 '<section><h2>交互延迟</h2>'+latency+'<p>首字和完成时间按每条请求统计。输出间隔汇总所有请求的相邻 token，同一次验证中一起发出的 token 也包括在内。</p></section>'+
 list.map(details).join('')+'</main></html>';
fs.writeFileSync(path.join(dir,'report.html'),html,{flag:'wx'});
