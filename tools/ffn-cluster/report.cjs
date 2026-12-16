const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path');
const dir=path.resolve('output',process.argv[2]||'ffn-cluster');
const read=f=>fs.readFileSync(path.resolve(dir,f),'utf8').trim();
const {final:F,runs}=JSON.parse(read('results.json'));
const data=read('coverage.csv').split(/\r?\n/).slice(1).map(x=>x.split(','));
const sizes=read('sizes.txt').split(/\r?\n/).map(x=>x.split(' ').map(Number));
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const queries=fs.readFileSync(read('set.txt'),'utf8').trim().split(/\r?\n/).slice(1).map(x=>x.split('\t'));
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const names={base:'原版布局',full:'完整重排',safe:'保守跳算',safe_mask:'保守 · 算后清零',fast:'较大幅度跳算',mask:'较大幅度 · 算后清零',heat:'仅按贡献排序后跳算'};
const layouts=['original','hot','cluster'];
assert.equal(data.length,108);
const means=layouts.map(l=>[l,...[3,4,5,6,7,8].map(k=>mean(data.filter(r=>r[1]===l).map(r=>+r[k])))]);
console.log(means);
for (const layout of layouts) {
 const rows=data.filter(r=>r[1]===layout);
 assert.equal(rows.length,36);
 assert(rows.every(r=>+r[2]===F.base.tokens-32 && r.length===9 && r.slice(2).every(v=>Number.isFinite(+v))));
}
const f=(n,k=2)=>n.toFixed(k);
const pct=(a,b)=>f((a/b-1)*100)+'%';
const html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen3-4B · FFN 共同激活与重排实测</title>',
'<style>body{margin:auto;padding:30px 5vw 70px;max-width:1070px;background:#f8f9fa;color:#1f3443;font:16px/1.7 system-ui,"Microsoft YaHei";font-variant-numeric:tabular-nums}small,aside{color:#506575}h1{line-height:1.2;margin:12px 0}h2{margin:36px 0 12px;font-size:21px}section{overflow:auto}table{background:white;border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:right;padding:9px;border-bottom:1px solid #e2e7e9;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#153648;color:white;font-weight:500}b{color:#00716a}tr:hover td{background-color:#edf5f7}details{border-top:1px solid #dce4e9;padding:10px 0}summary{cursor:pointer}article{background:white;padding:12px;margin:8px 0;white-space:pre-wrap;overflow-wrap:anywhere}i{background:#3d849d;height:8px;display:inline-block;vertical-align:middle;margin-right:10px}em{font-style:normal;color:#a45224}aside{font-size:14px;margin:8px 0}</style>',
'<small>AIOS　/　CPU 实测　　Qwen3-4B-Instruct-2507　·　Q4_K_M</small><h1>共同激活聚类，能省掉多少读取？</h1>',
'<p>32 道新题，1、2、4、8 路混合，正反序各跑一次。核对输出变化时以完整的 token ID 序列和停止原因为准。点击文末的问题可查看回答。</p>'];
function table(headers,rows){
 html.push('<section><table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>');
 for(const row of rows)html.push('<tr>'+row.map(v=>'<td>'+v+'</td>').join('')+'</tr>');
 html.push('</tbody></table></section>');
}
html.push('<h2>01　真实推理</h2>');
const modes=['base','full','safe_mask','safe','mask','fast','heat'];
table(['执行方式','前向权重 MiB','相对原版','首轮 t/s','反序 t/s','平均 t/s','首字中位 ms','变化题数'],modes.map(k=>{
 const v=F[k],p=runs.filter(r=>r.name===k);
 return [names[k],f(v.totalMiB),pct(v.totalMiB,F.base.totalMiB),...p.map(r=>f(r.values.tps)),f(v.tps),f(v.first),v.changed.length+'/32'];
}));
html.push('<aside>每次投影按 CPU 内核实际派发的权重块计一次，按前向次数归一。包含 Gate、Up、Down、注意力投影与输出头。没有硬件 DRAM 计数，也没有把缓存命中当成访问内存。首字与吞吐不含启动、权重装载、预热和重复请求。</aside>');
html.push('<h2>02　不同并发下的总吞吐</h2>');
table(['执行方式','单路','2 路','4 路','8 路','输出 token','前向次数','每输出 token 权重 MiB'],modes.map(k=>[names[k],...[1,2,4,8].map(n=>f(F[k]['tps'+n])),F[k].tokens,F[k].count,f(F[k].bytesPerToken)]));
html.push('<aside>各并发组题目不同，仅沿列比较。相同掩码下，算后清零版和实际跳算版的输出逐题一致。分歧题数不等同于错误题数。</aside>');
html.push('<h2>03　请求延迟和进程开销</h2>');
const duration=(v,k)=>v[k+'First']==null?'—':f(v[k+'First'],1)+' / '+f(v[k+'End'],1);
table(['请求分组','原版','完整重排','保守跳算','较大幅度跳算','仅按贡献排序'],[
 ['short','短问'],['long','长问'],['brief','简答'],['medium','中等长度'],
 ['miss','无私有前缀命中 × '+F.base.missN],['hit','私有前缀命中 × '+F.base.hitN],['repeat','重复请求 × 1']
].map(([k,label])=>[label,...['base','full','safe','fast','heat'].map(m=>duration(F[m],k))]));
html.push('<aside>每格为首 token / 结束耗时的中位数，单位毫秒。按题集标签及实际缓存命中分组，重复请求独立列出。首字 P95 和间隔 P95 分别按每轮请求和各请求内回调间隔统计。</aside>');
table(['执行方式','首字 P95 ms','间隔 P95 ms','CPU 秒','峰值工作集 MiB','私有峰值 MiB'],modes.map(k=>{
 const v=F[k];return [names[k],f(v.p95),f(v.gap95),f(v.cpu),f(v.peak/2**20),f(v.privatePeak/2**20)]
}));
html.push('<aside>进程数据包含启动、预热和额外请求。私有内存每 50 毫秒采样，工作集取系统峰值。各项先按轮统计，再取两轮均值。</aside><h2>04　高贡献通道的集中程度</h2>');
html.push('<p>基于未裁减的新题轨迹，统计每层前 973 个高贡献通道会触及多少块。条形越短表示越集中。此处事后才知道活跃集合，不能将块数差直接视为实测加速。</p>');
const bar=(n,color)=>'<i style="width:'+f(n/608*115)+'px;background:'+color+'"></i>'+f(n,1);
const groupRow=(label,vals,ks)=>[label,...vals.map((n,i)=>bar(n,['#8294a1','#377a9b','#117e72'][i])),...ks];
const tableRows=[groupRow('平均',means.map(r=>r[1]),['—','—'])];
for(let l=0;l<36;l++){
 const vals=layouts.map(k=>+data.find(r=>r[1]===k&&+r[0]===l)[3]);
 tableRows.push(groupRow(l,vals,sizes[l]));
}
table(['层','原始块数 / 608','按贡献排序','共同激活聚类','保守保留通道','较大幅度保留通道'],tableRows);
table(['排列','前 973 覆盖块 / 608','非零块 / 608','前 973 覆盖大块 / 38','非零大块 / 38'],means.map(([k,a,b,c,d],i)=>[['原始','按贡献排序','共同激活聚类'][i],f(a),f(c),f(b),f(d)]));
html.push('<aside>小块对应 Gate/Up 的 16 个通道，大块模拟 Down 的 256 个通道。非零按原版量化激活与 Down 列范数的乘积统计。聚类后大部分块仍有非零贡献。</aside>');
const limited=read(runs.find(r=>r.name==='base').file).split(/\r?\n/).filter(l=>l.startsWith('ROW\t')).slice(0,32).filter(l=>l.split('\t')[6]==='limit').length;
html.push('<h2>05　逐题输出对照</h2><aside>显示本轮输出上限内的内容，部分回答被截断。题号从 0 开始。原版有 '+limited+' 题触达上限，逐题差异仅用于检查输出一致性。</aside>');
const raw={};
for(const m of ['base','full','safe','fast','heat']){
 raw[m]=read(runs.find(r=>r.name===m).file).split(/\r?\n/).filter(l=>l.startsWith('ROW\t')).map(l=>l.split('\t')[14]);
}
for(let i=0;i<32;i++){
 const tags=['safe','fast','heat'].filter(k=>F[k].changed.includes(i)).map(k=>names[k]);
 html.push('<details><summary>'+i+'　'+esc(queries[i][6])+'　<em>'+esc(tags.length?'变化 · '+tags.join(' / '):'均一致')+'</em></summary>');
 for(const k of ['base','safe','fast','heat']){
  const text=raw[k][i];let decoded;try{decoded=JSON.parse(text)}catch{decoded=text}
  html.push('<article><b>'+names[k]+'</b>\n'+esc(k!=='base'&&!F[k].changed.includes(i)?'与原版一致':decoded)+'</article>');
 }
 html.push('</details>');
}
html.push('</html>');
fs.writeFileSync(dir+'/report.html',html.join('\n'));
