const fs=require('fs'),assert=require('assert/strict');
const root=process.argv[2]||'output/cpu-ffn',mixed=process.argv.includes('--mixed');
const stage=mixed?'mixed':process.argv.includes('--replay')?'replay':'fresh',second=stage!=='fresh';
const s=JSON.parse(fs.readFileSync(root+'/'+stage+'-'+'summary.json','utf8'));
const target=stage==='replay'?'fast':'flow',control=mixed?'fast':'pick';
const cells=s.cells.filter(a=>a.stage===stage),qs=fs.readFileSync(s.set,'utf8').trim().split('\n').slice(1).map(l=>l.split('\t'));
const f=(x,d=2)=>x==null?'—':x.toFixed(d);
const change=(x,y)=>f(100*(x/y-1))+'%';
const esc=x=>String(x).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
function table(keys,rows){
 return '<div><table><thead><tr>'+keys.split('|').map(a=>'<th>'+a+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(a=>'<td>'+a+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
const name=r=>(r.kind==='fix'?'固定题':second?'0021 回归':'新题')+' · '+r.c+' 路 / '+r.n+' 请求';
const find=(a,k,c)=>cells.find(r=>r.arm===a&&r.kind===k&&r.c===c);
const tags=cells.filter(r=>r.arm===target).sort((a,b)=>a.kind.localeCompare(b.kind)||a.c-b.c);
const key=r=>r.kind+'-'+r.c;
let out=`<!doctype html><html lang="zh-CN"><meta charset=utf-8><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FFN 分块与 Q6 共享解包 · ${stage}</title>
<style>body{font:15px/1.7 'Segoe UI','Microsoft YaHei',sans-serif;color:#18303d;background:#eef4f6;margin:3vw auto;max-width:1440px;padding:0 2vw}header,section,details{background:white;border-radius:12px;padding:18px 24px;margin:18px 0}header{background:#143642;color:white}h1,h2{margin:0;font-size:1.45em}div{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:6px 9px;text-align:right;white-space:nowrap;border-bottom:1px solid #dfebed}th{background:#e3f1f2}td:first-child,th:first-child{text-align:left}tr:hover{background:#f3faf8}a,summary{color:#096566}summary{cursor:pointer}p{max-width:105ch}details:target{outline:2px solid #188974}</style>
<header><h1>FFN 分块与 Q6 共享解包 · ${second?'0021 持续 8 路回归':'新题全程对照'}</h1>
<p>main d05af3d、对照 ${control} 实验版和 ${target}　·　Qwen3-4B Q4_K_M　·　12 线程　·　种子 ${s.set.split('-').at(-1).split('.')[0]}</p>
<p>固定题核对 ${s.fixed} 条，题集核对 ${s.setCompared} 条，差异 ${s.mismatches.length} 条。未把独立探测和预热计入吞吐。</p></header>
<section><h2>同场全程吞吐 · token/s</h2>
<p>多轮按总输出除以总墙钟时间，包含提示处理和最后收尾。main 最多接收 8 路。48、64 路使用 main 8 路执行同一队列的结果作容量参考。按相同并发判断改动请看与 ${control} 的对比。单路只有一轮。</p>
${table('工作量|main|对照 '+control+'|候选|相对 main|相对 '+control+'|前向 main / 旧 / 新|计算位置 main / 旧 / 新',tags.map(r=>{
 const m=find('main',r.kind,Math.min(r.c,8)),d=find(control,r.kind,r.c);
 assert(m.n===r.n&&m.t===r.t&&d.t===r.t);
 return ['<a href="#'+key(r)+'">'+name(r)+'</a>',f(m.tps),f(d.tps),f(r.tps),change(r.tps,m.tps),change(r.tps,d.tps),[m.forwards,d.forwards,r.forwards].join(' / '),[m.positions,d.positions,r.positions].join(' / ')];
}))}</section>
<section><h2>计时和候选采纳</h2><p>延迟单位为毫秒。短、长输出分别以 16、64 个生成上限分组，固定题不分组。前向、位置、采纳和扫描节省次数均为每轮值。选词扫描次数按软件调用计算，没有测量物理内存带宽。</p>
${table('工作量|版本|每轮吞吐|每步均值|预测耗时|采纳 / 提议|省词表扫描|首字 P95|短首字 P95|长首字 P95|间隔 P95|完成 P95',cells.slice().sort((a,b)=>a.c-b.c||a.kind.localeCompare(b.kind)).map(r=>[name(r),r.arm,r.rounds.map(x=>f(x)).join(' / '),f(r.stepMs),f(r.headMs),r.accepted+' / '+r.offered,r.tiles?.[2]||0,...[r.latency.ttft95,r.short?.ttft95,r.long?.ttft95,r.latency.gap95,r.latency.p95].map(x=>f(x,1))]))}
<p>${['main',control,target].map(k=>'<a href="'+stage+'/'+k+'.log">'+k+' 逐请求日志</a>').join('　')}　<a href="${stage}/order.tsv">轮次顺序</a>　<a href="${stage}.csv">进程资源采样</a></p></section>`;
for(const r of tags){
 const m=find('main',r.kind,Math.min(r.c,8)),d=find(control,r.kind,r.c);
 out+='<details id="'+key(r)+'"><summary>'+name(r)+'</summary>';
 if(r.kind==='set'){
   out+=table('原题|输入|输出|停止|main 完成 P95|对照 '+control+' 完成 P95|候选完成 P95',qs.map((q,i)=>[esc(q[6]),s.inputs[i][1],s.inputs[i][2],s.inputs[i][3]?'EOS':'上限',...[m,d,r].map(z=>f(z.perQuestion[i].p95,1))]));
 }else out+='<p>固定题来自 main 历史题库，使用其前 '+r.c+' 道。三组每轮均输出 '+r.t+' 个 token。</p>';
 out+='</details>';
}
out+='<script>function openRow(){const el=document.getElementById(location.hash.slice(1));if(el){el.open=true;el.scrollIntoView()}}window.onhashchange=openRow;openRow()</script></html>';
assert(!/undefined|NaN/.test(out));fs.writeFileSync(root+'/'+stage+'.html',out,{flag:'wx'});
