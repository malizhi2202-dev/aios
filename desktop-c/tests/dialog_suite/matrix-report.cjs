// Build the searchable report directly from both manifests. Nothing is fetched at view time.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {compareAll,readManifest}=require('./all-sets.cjs')
const [previous,current]=process.argv.slice(2)
const old=readManifest(previous),latest=readManifest(current)
const summary=compareAll(old,latest)
const dest=path.dirname(path.resolve(current))
const save=(name,s)=>fs.writeFileSync(path.join(dest,name),s)
const rows=[],table=[],seeded=[]
const count=(arr)=>arr.filter(r=>r.pass).length
const inputs=r=>r.steps?.length??1
for(const [set,{rows:items}] of Object.entries(latest)){
  const past=old[set]?.rows
  const corpus=JSON.parse(fs.readFileSync(path.join(__dirname,(set==='fixed'?'aios-1500':set)+'.json')))
  if(corpus.seed!==undefined)seeded.push(set+' · '+corpus.seed)
  table.push([set,items.length,items.reduce((n,r)=>n+inputs(r),0),past?count(past):'首次',count(items),items.length-count(items)])
  for(const [i,r] of items.entries()){
    const before=past?.[i]
    const tag=!before?'首次评测':before.pass?r.pass?'持续通过':'新增退步':r.pass?'已修复':'仍未通过'
    const entry=r.steps?.length===1?'单步':r.steps?'多步':'问答'
    const kind=(!past?set+' · ':'')+r.kind
    rows.push({...r,set,kind,change:tag,old:before?.pass,previous:before&&!r.pass?(before.answer??before.why):undefined,
      tags:[set,entry,tag,...(r.group==='能力边界'?['只验证能力说明']:[]),...r.tags]})
  }
}
assert.equal(rows.length,summary.n)
const failures=rows.filter(r=>!r.pass)
const steps=rows.reduce((n,r)=>n+inputs(r),0)
const fresh=rows.filter(r=>r.old===undefined)
const stats={...summary,inputs:steps,first:fresh.length,firstPassed:count(fresh),seeds:seeded,
  groups:[],previousPassed:rows.filter(r=>r.old===true).length,commonPassed:count(rows.filter(r=>r.old!==undefined))}
for(const name of new Set(rows.map(r=>r.group))){
 const g=rows.filter(r=>r.group===name)
 stats.groups.push({group:name,n:g.length,passed:count(g),failed:g.length-count(g)})
}
save('gate-all.json',JSON.stringify(stats,null,2)+'\n')
const brief='本轮 '+rows.length+' 项，共 '+steps+' 条输入。通过 '+summary.passed+' 项，未通过 '+failures.length+' 项。与上轮共有 '+(rows.length-fresh.length)+' 项，其中新增失败 '+summary.regressed.length+' 项，修复 '+summary.recovered.length+' 项。'
const scope='按用例计数。单步包含同一功能的不同说法、按键和点击。多步用例的每一步都通过才算通过。能力边界只验证是否说明限制，不能据此宣称设备可用。'
const method='离线 VMware 来宾使用测试版工作台，文字由来宾编辑器提交。@click 是 1024×768 下的指针事件，@ 加字母是 Ctrl 组合键，@esc、@tab 为单键。未覆盖物理键盘、拼音组词、真实语音、宿主机操作和实体充电设备。'
const notes='面板编号 0–7 分别为桌面、工作台、电脑、资源管理器、任务管理器、回收站、应用中心、系统设置。openMask 的第 n 位表示 n 号应用打开。文件和目录共用每工作区 8 个槽位。部分场景共享工作盘，前一步失败可能影响后续检查。'
const intro=[brief,scope,method,notes,'随机批次与种子　'+seeded.join('，')]
const heading=['题集','项数','输入数','上次通过','本次通过','未通过']
const markdown=['# AIOS 系统入口与操作复测','',...intro.flatMap(t=>[t,'']),
 '| '+heading.join(' | ')+' |','|---|---:|---:|---:|---:|---:|',...table.map(r=>'| '+r.join(' | ')+' |'),'',
 '## 逐组统计','','| 分组 | 通过 | 合计 | 未通过 |','|---|---:|---:|---:|',
 ...stats.groups.map(g=>'| '+[g.group,g.passed,g.n,g.failed].join(' | ')+' |'),'',
 '## 未通过项','']
for(const r of failures){
 markdown.push('### #'+r.id+' '+r.group+' · '+r.change,'',r.q,'',r.why,'')
 if(r.previous)markdown.push('上轮记录','',...String(r.previous).split('\n').map(t=>'    '+t),'')
 for(const s of (r.steps||[r]).filter(s=>s.issues?.length||!r.steps)){
  if(r.steps)markdown.push('第 '+s.step+' 步　'+s.q,'')
  markdown.push('预期　'+(s.want?JSON.stringify(s.want):s.expect),'','实测　'+s.panel,'',...String(s.answer||s.status||'（空）').split('\n').map(t=>'    '+t),'')
 }
}
save('问题汇总.md',markdown.join('\n')+'\n')
const links=[1641,1693,1701,1702,1703,1704,1705,1706].filter(id=>id<=rows.length).map(id=>'<button onclick="pick('+id+')">#'+id+'</button>').join(' ')
const overview='<section><h2>逐项回归与新增场景</h2><p>'+brief+'</p><table>'+[heading,...table].map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table><p>复查窗口与目录　'+links+'</p><button id="failures">只看失败</button>'+intro.slice(1).map(t=>'<p>'+t+'</p>').join('')+'</section>'
let html=fs.readFileSync(path.join(__dirname,'report.html'),'utf8')
  .replace('对话与操作实测</h1>','系统入口与操作复测</h1>')
  .replace('</style>','section{overflow:auto}td{padding:4px 14px;text-align:right;border-bottom:1px solid #dae5e8}td:first-child{text-align:left}tr:first-child{font-weight:bold}section button{margin:2px}</style>')
  .replace(/<section><h2>[\s\S]*?<\/section>/,()=>overview)
  .replace("let s='<p>'+esc(x.why)","let s='<p>'+esc(x.set)+' · '+esc(x.change)+'</p>'+(x.previous?'<p>上轮</p><pre>'+esc(x.previous)+'</pre>':'')+'<p>'+esc(x.why)")
  .replace("pos(r)+' · 窗口调用 '","pos(r)+' · 起点 '+esc(r.initialPanel??'延续或新会话')+' · 窗口调用 '")
  .replace("esc(r.status)+'</small>","esc(r.status)+'</small><p class=\"sub\">'+esc(JSON.stringify({openMask:r.openMask,split:r.split,maximized:r.maximized,terminalVisible:r.terminalVisible,terminalMax:r.terminalMax,recycled:r.recycled,draft:r.draft}))+'</p>")
  .replace("$('clear').onclick=reset","$('failures').onclick=()=>{reset();$('pass').value='未通过';render()}\n$('clear').onclick=reset")
  .replace('__DATA__',()=>JSON.stringify(rows).replaceAll('<','\\u003c'))
save('index.html',html)
const vm=require('node:vm')
const nodes={}
function node(){return {value:'',children:[],replaceChildren(){this.value=''},add(){},appendChild(x){this.children.push(x)},scrollIntoView(){}}}
const get=id=>nodes[id]??=node()
get('results').textContent=html.split('type="application/json">')[1].split('</script>')[0]
const ctx={document:{getElementById:get,createElement:node},Option:class{}}
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],ctx)
get('failures').onclick()
assert(get('count').textContent.startsWith('筛选到 '+failures.length+' 项'))
for(const id of [1,1641,1701,2001,2801,rows.length].filter(n=>n<=rows.length)){
 ctx.pick(id)
 assert(get('list').innerHTML.includes('#'+id+'</span>'))
}
assert.equal(JSON.parse(get('results').textContent).length,rows.length)
console.log(brief,table)
if(!summary.noNewFailures)process.exitCode=1