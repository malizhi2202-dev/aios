// Render the verified, paired measurements only. No network resources required.
const fs=require('node:fs'),path=require('node:path');
const root=process.argv[2]||'output/cpu-consensus';
const data=JSON.parse(fs.readFileSync(path.join(root,'summary.json'),'utf8'));
const questions=fs.readFileSync(data.setPath,'utf8').trim().split(/\r?\n/).slice(1).map(l=>l.split('\t'));
const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const fmt=n=>n.toFixed(2),pct=x=>(x>0?'+':'')+fmt(x)+'%';
function section(name,title){
 const x=data[name],a=x.all.prior,b=x.all.vote;
 const delta=n=>'<b class="'+(n>0?'up':'down')+'">'+pct(n)+'</b>';
 const table=(head,rows)=>'<div class="scroll"><table><thead><tr>'+head.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
 const top=table(['指标','上一版动态预测','增加多数投票'],[
  ['整体吞吐 · token/s',fmt(a.tps),fmt(b.tps)],
  ['首字中位 · ms',fmt(a.firstMs),fmt(b.firstMs)],
  ['输出间隔 P95 · ms',fmt(a.p95GapMs),fmt(b.p95GapMs)],
  ['每轮前向次数',a.steps/2,b.steps/2],
  ['每轮计算位置',a.positions/2,b.positions/2],
  ['每轮采纳 token',a.accepted/2,b.accepted/2]]);
 const detail=table(['批次','场景与输入','输出数','替换 / 猜对 / 损失','前向次数','上版 t/s','投票 t/s','速度变化'],
 x.details.map(r=>[r.batch,r.ids.map(i=>'<strong>'+esc(questions[i][5])+'</strong> '+esc(questions[i][6])).join('<br>'),
 r.tokens,[r.tries,r.wins,r.losses].join(' / '),r.steps.join(' → '),fmt(r.tokens*1e6/r.priorUs),fmt(r.tokens*1e6/r.voteUs),delta(r.gain)]));
 return '<section id="'+name+'"><h2>'+title+'　'+delta(x.all.gain)+'</h2><p>两轮分别为 '+pct(x.phases[0].gain)+' 和 '+pct(x.phases[1].gain)+'。配对重采样 95% 区间为 '+pct(x.interval[0])+' 至 '+pct(x.interval[1])+'。</p>'+top+
 '<p>每轮更换 '+b.tries/2+' 次首猜，新猜对 '+b.wins/2+' 次，替换了 '+b.losses/2+' 次本可命中的旧猜测。'+x.signal.stepsDown+' 批减少前向，'+x.signal.stepsUp+' 批增加前向。</p>'+
 detail+'</section>';
}
const html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CPU 隐藏状态多数投票实验</title>'+
 '<style>body{font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif;background:#f3f5f7;color:#172d42;margin:0}main{max-width:1140px;margin:auto;padding:4vw}h1{line-height:1.25}h2{font-size:22px}.up{color:#11684d}.down{color:#9e3b22}section{margin:24px 0;padding:16px 22px;background:white;border-radius:12px}a{color:#0e5870}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:9px;border-bottom:1px solid #dde5ea;text-align:right;white-space:nowrap}th{background:#183b50;color:white}td:first-child,th:first-child{text-align:left}table:has(th:nth-child(4)) td:nth-child(2){text-align:left;min-width:240px;white-space:normal}strong{color:#226175}.scroll{overflow:auto}tr:nth-child(even){background:#f7fafb}p{font-size:15px}</style>'+
 '<main><small>AIOS　/　dev　/　Qwen3-4B Q4_K_M　/　'+esc(path.basename(data.setPath))+'</small><h1>相似记录投票能节省几次前向？</h1>'+
 '<a href="#solo">单路 32 题</a>　<a href="#mixed">混合 10 批</a>　<a href="summary.json">统计明细</a>'+
 '<p>两轮在同一题目上交换先后顺序。合计吞吐按总输出量除以总批次耗时。每行按两次平均耗时计算速度，混合场景列出整批吞吐。预热和额外重放不计入表内。</p>'+
 section('solo','单路')+section('mixed','混合并发')+'</main></html>';
fs.writeFileSync(path.join(root,'report.html'),html,{flag:'wx'});
