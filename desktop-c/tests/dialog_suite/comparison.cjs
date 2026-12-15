// Reuse the local, dependency-free report viewer and include all four replays.
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const dir = path.resolve(process.argv[2])
const load = name => JSON.parse(fs.readFileSync(path.join(dir,name),'utf8'))
const first = load('round1.json')
const middle = load('round2.json')
const third=load('round3.json')
const last = load('round4.json')
assert.equal(third.corpusSHA256,last.corpusSHA256)
assert.equal(middle.corpusSHA256,last.corpusSHA256)
assert.equal(first.corpusSHA256,last.corpusSHA256)
assert.equal(last.rows.length,1500)
assert.equal(first.rows.length,1500)
const counts = {}
const rows = last.rows.map((r,i)=>{
  const prior = first.rows[i]
  const second=middle.rows[i]
  const prev=third.rows[i]
  assert.equal(prev.id,r.id)
  assert.equal(prev.q,r.q)
  assert.equal(second.id,r.id)
  assert.equal(second.q,r.q)
  assert.equal(r.id,i+1)
  assert.equal(r.q,prior.q)
  assert.equal(r.beforePass,prior.beforePass)
  assert.equal(typeof r.pass,'boolean')
  assert.equal(typeof prior.pass,'boolean')
  if(r.steps)assert.deepEqual(r.steps.map(s=>[s.q,s.cont,s.want]),prior.steps.map(s=>[s.q,s.cont,s.want]))
  if(!r.pass) {
    // Count the first failure reason only, even if a second check failed.
    const reason=r.tags.find(t=>t!=='超出字数约束'&&t!==r.delta)||r.tags[0]
    counts[reason]??=[]
    counts[reason].push(r.id)
  }
  const change=prior.pass?(r.pass?'首轮和最终版均通过':'较首轮退步'):(r.pass?'较首轮修复':'仍未通过')
  const vsSecond=second.pass?(r.pass?'第二轮后保持通过':'较第二轮退步'):(r.pass?'较第二轮修复':'第二轮后仍未通过')
  const vsThird=prev.pass?(r.pass?'上轮通过且保持':'较第三轮退步'):(r.pass?'较第三轮修复':'上轮起仍未通过')
  return {...r,tags:[vsThird,change,vsSecond,...r.tags],change,thirdPass:prev.pass,thirdAnswer:prev.answer,secondPass:second.pass,secondAnswer:second.answer,initialPass:prior.pass,initialAnswer:prior.answer,
    initialWhy:prior.why,initialIssues:prior.steps?.filter(s=>s.issues.length).map(s=>s.issues)}
})
const groups = [['全部',rows],...['系统问答','操作场景','其他问答'].map(k=>[k,rows.filter(x=>x.kind===k)]),
  ['其中网络与宿主机',rows.slice(0,200)],['其中系统概念',rows.slice(900,1000)]]
const metrics = groups.map(([name,a])=>{
  const count = f=>a.filter(f).length
  return {name,n:a.length,before:count(x=>x.beforePass),first:count(x=>x.initialPass),second:count(x=>x.secondPass),third:count(x=>x.thirdPass),last:count(x=>x.pass),
    fixed:count(x=>!x.thirdPass&&x.pass),regressed:count(x=>x.thirdPass&&!x.pass),
    outstanding:count(x=>!x.pass)}
})
assert.equal(Object.values(counts).flat().length,metrics[0].outstanding)
const meta={metrics,thirdRegressions:rows.filter(x=>x.thirdPass&&!x.pass).map(x=>x.id),secondRegressions:rows.filter(x=>x.secondPass&&!x.pass).map(x=>x.id),failures:counts,regressions:rows.filter(x=>x.change==='较首轮退步').map(x=>x.id),
  baselineTransitions:{improved:rows.filter(x=>x.pass&&!x.beforePass).length,regressed:rows.filter(x=>!x.pass&&x.beforePass).length},
  interrupted:[first,middle,third,last].map(report=>report.rows.filter(x=>x.tags.includes('未正常收尾')).length),
  stateErrors:[first,middle,third,last].map(report=>report.rows.filter(x=>x.tags.includes('意外操作')).length)}
const table = '<table><thead><tr><th>分类</th><th>总数</th><th>原始记录</th><th>首轮通过</th><th>第二轮通过</th><th>第三轮通过</th><th>第四轮通过</th><th>转通过</th><th>退步</th><th>仍需处理</th></tr></thead><tbody>'+
  metrics.map(m=>'<tr>'+Object.values(m).map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
let html = fs.readFileSync(path.join(__dirname,'report.html'),'utf8')
  .replace('对话与操作实测</h1>','1,500 项全量复测</h1>')
  .replace('</style>', 'table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:8px;border-bottom:1px solid #dae5e8;white-space:nowrap}td:first-child,th:first-child{text-align:left}tr:first-child td{font-weight:bold;color:#116958}section{overflow:auto}section button{margin:3px}pre{overflow-wrap:anywhere}</style>')
  .replace(/<section><h2>[\s\S]*?<\/section>/,
   '<section><h2>四轮复测对照</h2>'+table+
   '<p>原始记录沿用题集保存的历史判定。四轮均在独立虚拟机运行，采用相同检查规则。转通过和退步均按第三轮与第四轮对比。通过总数增加也要处理退步。网络、系统概念是系统问答的子集。</p>'+
   '<p>相对第三轮　<button onclick="byTag(\'较第三轮退步\')">退步 '+meta.thirdRegressions.length+' 项</button><button onclick="byTag(\'较第三轮修复\')">修复项</button></p>'+
   '<p>相对首轮　<button onclick="byTag(\'较首轮修复\')">较首轮修复</button><button onclick="byTag(\'较首轮退步\')">较首轮退步</button><button onclick="byTag(\'仍未通过\')">首轮和最终版均未通过</button></p>'+
   '<p>与历史记录对照　<button onclick="byTag(\'由通过转未通过\')">历史通过、本次未通过 '+meta.baselineTransitions.regressed+' 项</button>　历史记录未统一检查字数限制。</p>'+
   '<p>相对第二轮　<button onclick="byTag(\'较第二轮退步\')">退步 '+meta.secondRegressions.length+' 项</button><button onclick="byTag(\'较第二轮修复\')">修复项</button></p>'+
   '<p>未通过原因（每项按主因计一次）　'+Object.entries(counts).map(([t,ids])=>'<button onclick="byTag(\''+t+'\')">'+t+' · '+ids.length+'</button>').join('')+'</p>'+
   '<p>重点复查　<button onclick="pick(1)">本机 IP</button><button onclick="pick(101)">网络配置</button><button onclick="pick(716)">输入法</button><button onclick="pick(1497)">翻译打开终端</button><button onclick="pick(1498)">回收站计数</button></p>'+
   '<p class="sub">问答检查提交字节数、收尾、窗口、输入法、回收站计数，再按参考事实与格式要求复核。阿拉伯数字标明的字数上限按去掉空白后的字符数检查，含标点。没有设备查询接口且未能报告指定状态也判未通过。超长两题检查拒绝提示。</p>'+
   '<p class="sub">操作场景逐步比对原断言，全部通过才计分。面板 0–7 依次为桌面、工作台、电脑、文件、任务、回收站、应用、设置。文本经来宾编辑器提交，未覆盖实体键盘、语音、鼠标或拼音选词。语义由 AI 助手复核，有主观判断，展开题目可查看四轮原文。</p></section>')
  .replace('function body(x){',`function byTag(t){reset();$('tag').value=t;render();$('count').scrollIntoView({block:'center'})}
function body(x){`)
  .replace("let s='<p>'+esc(x.why)+'</p>'",`let s='<p>原始 '+pill({pass:x.beforePass})+'　首轮 '+pill({pass:x.initialPass})+'　第二轮 '+pill({pass:x.secondPass})+'　第三轮 '+pill({pass:x.thirdPass})+'　第四轮 '+pill(x)+'　'+esc(x.change)+'</p><p>'+esc(x.why)+'</p>'
 if(!x.steps)s+='<b>原始回答</b><pre>'+esc(x.beforeAnswer)+'</pre><b>首轮回答</b><pre>'+esc(x.initialAnswer)+'</pre><b>第二轮回答</b><pre>'+esc(x.secondAnswer)+'</pre><b>第三轮回答</b><pre>'+esc(x.thirdAnswer)+'</pre><b>第四轮回答</b>'`)
  .replace('[r.q,r.answer,r.why,','[r.q,r.answer,r.initialAnswer,r.secondAnswer,r.thirdAnswer,r.beforeAnswer,r.why,')
  .replace('__DATA__',()=>JSON.stringify(rows).replaceAll('<','\\u003c'))
assert(!html.includes('__DATA__'))
if(fs.existsSync(path.join(dir,'holdout.json'))){
  const extra=load('holdout.json')
  const rerun=load('holdout-replay.json')
  assert.equal(rerun.corpusSHA256,extra.corpusSHA256)
  const paired=rerun.rows.map((r,i)=>{
    const old=extra.rows[i]
    assert.equal(old.id,r.id)
    const status=old.pass?(r.pass?'持续通过':'新增退步'):(r.pass?'已修复':'持续未通过')
    return {...r,oldPass:old.pass,oldAnswer:old.answer,oldWhy:old.why,tags:[status,...r.tags]}
  })
  const now=paired.filter(x=>x.pass).length
  const passed=extra.rows.filter(x=>x.pass).length
  const message='<p>另测 <a href="holdout.html">扩展集 001</a>，首次 '+passed+' / '+extra.rows.length+'，修复后 '+now+' / '+extra.rows.length+'。不并入固定题集的分数。</p>'
  const overview='<section><h2>新增 150 项独立计分</h2><p>首次通过 '+passed+' 项，回归通过 '+now+' 项。下方统计为回归结果。首次用于检验新问法，修复后的分数不作为未见题成绩。</p><p>这批问题和预期在第三轮代码固定后编写。问答与固定题面做了精确去重，部分场景用于测试同类问题的新表达。操作题按全部步骤的实际状态判定。问答结合输入字节、收尾、面板、回收站计数和实际回答复核。</p><p><a href="index.html">返回固定回归集</a></p></section>'
  const extraPage=fs.readFileSync(path.join(__dirname,'report.html'),'utf8')
    .replace('对话与操作实测</h1>','扩展集 001 · 首测与回归</h1>')
    .replace(/<section><h2>[\s\S]*?<\/section>/,overview)
    .replace("let s='<p>'+esc(x.why)+'</p>'","let s='<p>首次 '+pill({pass:x.oldPass})+'　回归 '+pill(x)+'</p><p>首次　'+esc(x.oldWhy)+'</p>'+(x.steps?'':'<pre>'+esc(x.oldAnswer)+'</pre>')+'<p>回归　'+esc(x.why)+'</p>'")
    .replace('__DATA__',()=>JSON.stringify(paired).replaceAll('<','\\u003c'))
  fs.writeFileSync(path.join(dir,'holdout.html'),extraPage)
  meta.holdout={passed,n:extra.rows.length,summary:extra.summary,now,replay:rerun.summary,regressed:rerun.regressed}
  html=html.replace('<section><h2>四轮复测对照</h2>','<section><h2>四轮复测对照</h2>'+message)
}
if(fs.existsSync(path.join(dir,'blind.json'))){
  const fresh=load('blind.json')
  const passed=fresh.rows.filter(x=>x.pass).length
  meta.blind={passed,n:fresh.rows.length,summary:fresh.summary}
  const notice='<p>新题独立检验　<a href="blind.html">扩展集 002</a>　'+passed+' / '+fresh.rows.length+'。题目在本轮代码冻结后编写，未用于调试。</p>'
  html=html.replace('<section><h2>四轮复测对照</h2>','<section><h2>四轮复测对照</h2>'+notice)
  const page=fs.readFileSync(path.join(__dirname,'report.html'),'utf8')
    .replace('对话与操作实测</h1>','扩展集 002 · 独立检验</h1>')
    .replace(/<section><h2>[\s\S]*?<\/section>/,'<section><h2>第四轮冻结后新编的 50 项</h2><p>先固定题面、答案及操作断言，再交给同一版 VMware 来宾。与已知问题做了题面去重，但仍有相近主题。该批结果用于观察泛化表现，不计入原题分数。</p><a href="index.html">回到固定回归集</a></section>')
    .replace('__DATA__',()=>JSON.stringify(fresh.rows).replaceAll('<','\\u003c'))
  fs.writeFileSync(path.join(dir,'blind.html'),page)
}
const overview=[]
if(meta.blind && meta.holdout){
  const n=rows.length+meta.holdout.n+meta.blind.n
  const passed=metrics[0].last+meta.holdout.now+meta.blind.passed
  const regressed=meta.thirdRegressions.length+meta.holdout.regressed.length
  overview.push('本轮 VMware 离线实测 '+passed+' / '+n+'，仍有 '+(n-passed)+' 项未通过。与上轮共用的 '+(n-meta.blind.n)+' 项中，新增失败 '+regressed+' 项。新题首次通过 '+meta.blind.passed+' / '+meta.blind.n+'。')
  overview.push('操作场景按全部步骤判定，问答由 AI 助手结合实际输出复核。输入经测试驱动送入工作台，未覆盖物理键盘、输入法组词或语音识别。')
  html=html.replace('<section><h2>四轮复测对照</h2>','<section><h2>本轮总览</h2><p>'+overview.join('</p><p>')+'</p><h2>四轮复测对照</h2>')
}
fs.writeFileSync(path.join(dir,'index.html'),html)
fs.writeFileSync(path.join(dir,'summary.json'),JSON.stringify(meta,null,2)+'\n')
const markdown = ['# AIOS 全量复测','',...overview,'',
  '| 分类 | 总数 | 历史通过 | 首轮通过 | 第二轮通过 | 第三轮通过 | 第四轮通过 | 转通过 | 退步 | 未通过 |',
  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',...metrics.map(m=>'| '+Object.values(m).join(' | ')+' |'),'',
  '“转通过”和“退步”比较第三轮和第四轮。历史判定沿用原题集。末两行是系统问答的子集。','',
  '相对第三轮退步 '+meta.thirdRegressions.length+' 项，相对第二轮退步 '+meta.secondRegressions.length+' 项，相对首轮退步 '+meta.regressions.length+' 项。','',
  '按原始历史判定，'+meta.baselineTransitions.improved+' 项转通过，'+meta.baselineTransitions.regressed+' 项转未通过。历史评分和本次评分存在口径差异。','',
  '## 历史通过、本轮未通过','',
  ...rows.filter(x=>!x.pass&&x.beforePass).map(x=>'- #'+x.id+'　'+x.q+'　'+x.why),'',
  ...rows.filter(x=>!x.pass&&x.thirdPass).map(x=>'### 新退步 #'+x.id+'　'+x.q+'\n\n第三轮　'+x.thirdAnswer.replace(/\s+/g,' ')+'\n\n第四轮　'+x.answer.replace(/\s+/g,' ')+'\n'),
  '## 修复后未通过的项目','',
  ...Object.entries(counts).map(([k,ids])=>'- '+k+'（'+ids.length+'）　'+ids.join('、')),'',
  ...(meta.holdout?['## 新增扩展集','',...meta.holdout.summary.map((m,i)=>'- '+m.kind+'　首次 '+m.passed+' / '+m.n+'，回归 '+meta.holdout.replay[i].passed+' / '+m.n),'','回归未通过题号　'+load('holdout-replay.json').rows.filter(x=>!x.pass).map(x=>x.id).join('、'),'']:[]),
  ...(meta.blind?['## 代码冻结后的新题','',...meta.blind.summary.map(m=>'- '+m.kind+'　'+m.passed+' / '+m.n),'','未通过题号　'+load('blind.json').rows.filter(x=>!x.pass).map(x=>x.id).join('、'),'']:[]),
  ...(meta.holdout?['## 扩展集未通过项','',...['holdout-replay.json',...(meta.blind?['blind.json']:[])].flatMap(file=>load(file).rows.filter(r=>!r.pass).map(r=>'### #'+r.id+'　'+r.q+'\n\n'+r.why+'\n\n参考　'+(r.expect||'逐步断言')+'\n\n实测\n\n'+String(r.answer||r.why).split('\n').map(s=>'    '+s).join('\n')+'\n'))]:[]),
  '## 固定题集逐项核对','',
  ...rows.filter(x=>!x.pass).map(x=>'### #'+x.id+'　'+x.q+'\n\n'+x.why+'\n\n'+(x.expect?'参考　'+x.expect+'\n\n':'')+'实测\n\n'+String(x.answer||x.why).split('\n').map(s=>'    '+s).join('\n')+'\n')]
fs.writeFileSync(path.join(dir,'问题汇总.md'),markdown.join('\n')+'\n')
console.log(JSON.stringify(meta))
