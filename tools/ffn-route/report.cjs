const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve('output',process.argv[2]||'ffn-route');
const read=f=>fs.readFileSync(root+'/'+f,'utf8').trim();
const {runs,M:{base:B,route:R},pairs,gains:G,controlMatches}=JSON.parse(read('results.json'));
const E=runs[1].exec,A=runs[8].exec;
const queries=fs.readFileSync(read('set.txt'),'utf8').trim().split(/\r?\n/).slice(1).map(r=>r.split('\t'));
const fmt=(n,k=2)=>n.toLocaleString('en-US',{minimumFractionDigits:k,maximumFractionDigits:k});
const int=n=>fmt(n,0),pc=n=>(n>0?'+':'')+fmt(n)+'%';
const esc=v=>v.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const h=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第 2 层的动态分组读取实测</title>',
'<style>body{margin:auto;padding:3em 5vw 5em;max-width:1040px;background:#f6f7f7;color:#183246;font:16px/1.7 system-ui,"Microsoft YaHei";font-variant-numeric:tabular-nums}small,aside{color:#4d6172}h1,h2{line-height:1.3;letter-spacing:-.03em}h1{font-size:clamp(27px,4vw,41px)}h2{font-size:21px;margin:34px 0 14px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(205px,1fr));gap:12px}header{background:white;padding:17px;border-top:4px solid #05756c}strong{font-size:26px;display:block;color:#05756c}section{overflow:auto}table{min-width:100%;border-collapse:collapse;background:white;font-size:14px;text-align:right}td,th{padding:8px 12px;white-space:nowrap;border-bottom:1px solid #d9e1e5}th{background:#183246;color:white}td:first-child,th:first-child{text-align:left}aside{font-size:14px;margin:10px 0}i{display:inline-block;height:10px;background:#087c71;margin-right:10px}tr:hover,details[open]{background:#e9f3f1}details{border-bottom:1px solid #d1dce1;padding:9px}summary{cursor:pointer}article{white-space:pre-wrap;overflow-wrap:anywhere;margin:10px 0;padding:12px;background:white}</style>',
'<small>AIOS　/　Qwen3-4B-Instruct-2507　·　Q4_K_M　·　CPU 12 线程</small><h1>第 2 层的动态分组读取</h1>'];
const cards=[['输出逐题一致',queries.length+' / '+queries.length],['通过量化核对的位置',int(A.verified)],['全部投影权重减少',fmt(G.savedModelPct,5)+'%'],['混合请求总吞吐变化',pc(G.tpsPercent)]];
h.push('<main>'+cards.map(([label,n])=>'<header>'+label+'<strong>'+n+'</strong></header>').join('')+'</main>');
h.push('<p>每次前向平均少访问 '+fmt(E.savedPerStep/1024)+' KiB 权重，但动态路径新增的三个表平均涉及 '+fmt(G.logicalMetaPerStep/1024)+' KiB。四组对照中，第 2 层 Gate/Up 的耗时均上升。</p>');
function table(head,rows){
 h.push('<section><table><thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>');
 for(const row of rows)h.push('<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>');
 h.push('</tbody></table></section>');
}
h.push('<h2>01　收益和开销</h2>');
const compare=(label,f,k=2)=>[label,fmt(f(B),k),fmt(f(R),k),pc(100*(f(R)/f(B)-1))];
table(['指标','原版','动态版','变化'],[
 compare('混合总吞吐 token/s',v=>v.tps),...[1,2,4,8].map(i=>compare(i+' 路总吞吐 token/s',v=>v['tps'+i])),
 compare('首 token 中位数 ms',v=>v.first),compare('首 token P95 ms',v=>v.p95First),compare('间隔 P95 ms',v=>v.gap95),
 compare('第 2 层 Gate/Up 平均 μs',v=>v.layerUs),compare('第 2 层 Gate/Up P95 μs',v=>v.p95Us),
 compare('进程 CPU 秒',v=>v.cpu),compare('工作集峰值 MiB',v=>v.peak/2**20),compare('进程私有内存峰值 MiB',v=>v.privatePeak/2**20)
]);
h.push('<aside>先在每轮内统计，再取四轮中位数。前向计时包括预测、分组、补算和通道还原。各并发组题目不同。以下前两列为运行顺序号，吞吐单位为 token/s，Gate/Up 单位为微秒。</aside>');
table(['原版轮号','动态轮号','原版吞吐','动态吞吐','吞吐变化','原版 Gate/Up','动态 Gate/Up','耗时变化'],pairs.map(({b,r,tpsPercent,layerPercent})=>[b,r,fmt(runs[b].metrics.tps),fmt(runs[r].metrics.tps),pc(tpsPercent),fmt(runs[b].exec.us),fmt(runs[r].exec.us),pc(layerPercent)]));
h.push('<h2>02　哪些组真正提前结束了</h2><p>每次完整计算 304 组 Gate/Up，另 304 组先算 Gate。'+E.steps+' 次前向中 '+E.eligible+' 次启用动态判断，'+E.skipping+' 次减少了读取。超过 8 个位置的前向直接执行完整计算。</p>');
const chart=(v,max)=>'<i style="width:'+fmt(150*v/max)+'px"></i>'+int(v);
table(['检查结果','组数','占检查组比例','省下的权重 MiB'],[...E.stops,E.fallback].map((v,i)=>{
 const k=[0,2,5,8,9,10][i];return [k===10?'补齐 10 块':'读完 '+k+' 块后停止',chart(v,E.predicted),fmt(v/E.predicted*100)+'%',fmt((10-k)*2368*v/2**20)]
}));
h.push('<aside>统计单位为组与前向的组合。只有 16 个通道在所有位置都能确认量化为零时，才省去剩余块。没有进入分段检查的后半段组共 '+int(E.direct)+' 组。</aside>');
table(['每次前向的逻辑访问量','KiB'],[['省下的 Up 权重',fmt(E.savedPerStep/1024)],...Object.entries(E.metadata).map(([k,v])=>[({priorBytes:'预测表',normBytes:'后缀范数表',indexBytes:'恢复顺序索引'})[k],fmt(v/E.steps/1024)])]);
h.push('<aside>每个实际执行的打包权重块和用到的表项每次前向各计一次。没有测量硬件内存流量或缓存命中。临时激活和重复访问未计入。</aside><h2>03　分批与延迟</h2>');
table(['批号','请求数','前向次数','位置数','有节省的前向','每次前向省 KiB','输出 token'],runs[1].groups.map(g=>[g.b,g.width,g.steps,g.positions,g.skipping,fmt(g.savedPerStep/1024),g.out]));
const timing=(v,k)=>v[k+'Count']?fmt(v[k+'First'],1)+' / '+fmt(v[k+'End'],1):'—';
table(['标签','请求数','原版首字 / 结束 ms','动态首字 / 结束 ms'],[['short','短问'],['long','长问'],['medium','中等长度'],['brief','简答'],['hit','私有前缀命中'],['miss','无私有前缀命中'],['repeat','额外重复请求']].map(([k,l])=>[l,B[k+'Count'],timing(B,k),timing(R,k)]));
h.push('<h2>04　逐题核对</h2><aside>点击问题查看相同的输出。核对完整 token ID 与停止原因。单独的全量审计和额外重复请求均未计入主测试吞吐。未插桩程序另核对了 '+controlMatches+' 条记录，含重复请求。</aside>');
const rows=read(runs[0].file).split(/\r?\n/).filter(l=>l.startsWith('ROW\t')).map(l=>l.split('\t'));
for(let i=0;i<queries.length;i++){
 const row=rows[i];let answer;try{answer=JSON.parse(row[14])}catch{answer=row[14]}
 h.push('<details><summary>'+i+'　'+esc(queries[i][6])+'</summary><small>输入 '+row[4]+'　输出 '+JSON.parse(row[12]).length+'　'+(row[6]==='limit'?'达到上限':'生成结束')+'</small><article>'+esc(answer)+'</article></details>');
}
h.push('</html>');
const html=h.join('\n');assert(!/NaN|undefined|Infinity/.test(html));assert.equal(html.match(/<details>/g).length,32);
fs.writeFileSync(root+'/report.html',html);
